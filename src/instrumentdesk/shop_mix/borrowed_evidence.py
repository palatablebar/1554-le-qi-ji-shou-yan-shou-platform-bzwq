"""新店借证：用其他门店的成熟实绩支撑新店当班琴的二次验收。

新店（成熟历史窗内没有任何实绩的作业区）自身实绩不参与拟合与校准，
本模块只从有量测覆盖的他店借证。对每个供证店做留一稳健性检验：
撤去该店后若某张琴的二验结论跨线，或校准只剩一类实绩，该琴转人工判读。
转人工不占工位，也不拖累同店借证结论仍稳的琴。
"""
from dataclasses import dataclass

from ..consignment_eval.service import check_point, prepare_verification
from ..return_prior_claim.service import fit_model, predict

RISK_LINE = 0.5


@dataclass(frozen=True, slots=True)
class BorrowedTicket:
    key: str
    cohort: str
    estimate: float
    stable: bool
    reason: str
    supporters: tuple[str, ...]
    leave_one_out: tuple[dict, ...]
    base_method: str
    base_positives: int
    base_sample_size: int


@dataclass(frozen=True, slots=True)
class BorrowedEvidenceReport:
    new_cohorts: tuple[str, ...]
    tickets: tuple[BorrowedTicket, ...]
    supporters: tuple[str, ...]
    review_keys: tuple[str, ...]
    review_reasons: dict

    def evidence_rows(self):
        rows = []
        for ticket in self.tickets:
            rows.append({
                '单号': ticket.key,
                '新店分组': ticket.cohort,
                '借证估计': round(ticket.estimate, 4),
                '供证门店': '、'.join(ticket.supporters) if ticket.supporters else '—',
                '供证店数': len(ticket.supporters),
                '留一检验': '稳健' if ticket.stable else '转人工',
                '处置原因': ticket.reason,
            })
        return rows


def _mature(vectors):
    return tuple(row for row in vectors if row.observed and row.outcome in (0, 1))


def identify_new_cohorts(history_windows, live):
    """历史三个成熟窗内没有任何实绩的当班作业区即为新店。"""
    known = {row.cohort for window in history_windows for row in window}
    return tuple(sorted({row.cohort for row in live if row.cohort not in known}))


def evaluate_borrowed_evidence(features, live_checked, feature_stamp, *, line=RISK_LINE):
    """评估新店当班琴的借证稳健性。

    features 为 PreparedRuns；live_checked 为已校准的当班 Assessment 序列，
    用于取每张琴的基线估计。返回借证报告，供派单环节接入人工判读。
    """
    history = tuple(features.segments()[i][1] for i in range(3))
    new_cohorts = identify_new_cohorts(history, features.live)
    if not new_cohorts:
        return BorrowedEvidenceReport((), (), (), (), {})

    train, calibration, replay = history
    # 只借量测有覆盖的店：拟合窗内有成熟实绩的作业区才可作供证店，
    # 顺序按其在训练窗首次出现的工日排列，保证可复算。
    covered = {row.cohort for row in _mature(train)}
    supporters = tuple(dict.fromkeys(row.cohort for row in sorted(train, key=lambda item: (item.day, item.key))
                                     if row.cohort in covered))
    checked_by_key = {item.raw.key: item for item in live_checked}

    tickets = []
    review_keys = set()
    review_reasons = {}
    if not supporters:
        for cohort in new_cohorts:
            for vector in tuple(row for row in features.live if row.cohort == cohort):
                base = checked_by_key[vector.key]
                tickets.append(BorrowedTicket(vector.key, vector.cohort, base.estimate, False,
                                              'BORROW_NO_COVERAGE', (), (), 'none', 0, 0))
                review_keys.add(vector.key)
                review_reasons[vector.key] = 'BORROW_NO_COVERAGE'
        return BorrowedEvidenceReport(new_cohorts, tuple(sorted(tickets, key=lambda item: item.key)),
                                      (), tuple(sorted(review_keys)), review_reasons)

    base_kernel = fit_model(train, feature_stamp)
    calib_predictions = predict(base_kernel, _mature(calibration) + _mature(replay), feature_stamp)
    base_anchor = prepare_verification(calib_predictions)
    base_unusable = base_anchor.method == 'sparse-risk' or base_anchor.positives in (0, base_anchor.size)

    tickets = []
    review_keys = set()
    review_reasons = {}
    for cohort in new_cohorts:
        for vector in tuple(row for row in features.live if row.cohort == cohort):
            base = checked_by_key[vector.key]
            if base_unusable:
                tickets.append(BorrowedTicket(vector.key, vector.cohort, base.estimate, False,
                                              'BORROW_CALIBRATION_SINGLE_CLASS', supporters, (),
                                              base_anchor.method, base_anchor.positives, base_anchor.size))
                review_keys.add(vector.key)
                review_reasons[vector.key] = 'BORROW_CALIBRATION_SINGLE_CLASS'
                continue
            ticket = _evaluate_one(vector, train, _mature(calibration), _mature(replay),
                                   supporters, base_anchor, base, feature_stamp, line)
            tickets.append(ticket)
            if not ticket.stable:
                review_keys.add(ticket.key)
                review_reasons[ticket.key] = ticket.reason

    ordered = tuple(sorted(tickets, key=lambda item: item.key))
    return BorrowedEvidenceReport(new_cohorts, ordered, supporters,
                                  tuple(sorted(review_keys)), review_reasons)


def _evaluate_one(vector, train, calibration, replay, supporters,
                  base_anchor, base_check, feature_stamp, line):
    base_estimate = base_check.estimate
    base_decision = base_estimate >= line
    leave_one_out = []
    flipped = False
    single_class = False
    for shop in supporters:
        reduced_train = tuple(row for row in train if row.cohort != shop)
        reduced_calib_vectors = tuple(row for row in calibration + replay if row.cohort != shop)
        # 撤店后拟合样本不足以建模，或校准只剩一类实绩，借证都不可确认。
        insufficient = len(reduced_train) < 8
        if insufficient:
            anchor = None
            is_single = True
            calibrated_estimate = base_estimate
        else:
            kernel = fit_model(reduced_train, feature_stamp)
            anchor = prepare_verification(predict(kernel, reduced_calib_vectors, feature_stamp))
            is_single = anchor.method == 'sparse-risk' or anchor.positives in (0, anchor.size)
            if is_single:
                calibrated_estimate = base_estimate
            else:
                rescored = predict(kernel, (vector,), feature_stamp)[0]
                calibrated_estimate = check_point(rescored, anchor).estimate
        crosses = (calibrated_estimate >= line) != base_decision
        flipped = flipped or crosses
        single_class = single_class or is_single
        leave_one_out.append({
            '撤去门店': shop,
            '校准方式': 'insufficient-sample' if insufficient else anchor.method,
            '校准实绩': 0 if insufficient else anchor.size,
            '阳性实绩': 0 if insufficient else anchor.positives,
            '留一估计': round(calibrated_estimate, 4),
            '二验跨线': bool(crosses),
            '单类实绩': bool(is_single),
        })

    if single_class:
        reason, stable = 'BORROW_CALIBRATION_SINGLE_CLASS', False
    elif flipped:
        reason, stable = 'BORROW_RISK_FLIPS', False
    else:
        reason, stable = 'BORROW_STABLE', True
    return BorrowedTicket(vector.key, vector.cohort, base_estimate, stable, reason,
                          supporters, tuple(leave_one_out),
                          base_anchor.method, base_anchor.positives, base_anchor.size)
