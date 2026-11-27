from dataclasses import replace

import pytest

from instrumentdesk.authentication_window.contracts import Policy
from instrumentdesk.authentication_window.service import plan_jobs, recommend
from instrumentdesk.consignment_eval.contracts import Assessment
from instrumentdesk.consignment_eval.service import check_point, prepare_verification
from instrumentdesk.instrument_evidence.contracts import PreparedRuns, FeatureVector
from instrumentdesk.return_prior_claim.service import fit_model, predict
from instrumentdesk.shop_mix.borrowed_evidence import evaluate_borrowed_evidence, identify_new_cohorts

SHOPS = ('甲店', '乙店', '丙店')
RAW = (5.0, 3.0, 120.0, 12.0, 105.0, 20.0)
STAMP = 'feature-v1'
# 各店训练样本量不同且特征取固定值，撤店会移动训练中位数阈值（0.2 → -1.0）。
SHOP_SPEC = (('甲店', 9, -1.0), ('乙店', 7, 0.2), ('丙店', 5, 1.0))
FLIP_VALUE = 0.3      # 全量阈值 0.2 下落高档(0.74)；撤乙/丙店阈值 -1.0 后落低档(0.343)
STEADY_VALUE = -1.0   # 任何留一下都在低档，结论不跨线


def vector(key, cohort, day, *, outcome=0, observed=True, values=None, missing=(), excursions=()):
    return FeatureVector(key=key, cohort=cohort, day=day,
                         values=values or (0.1, -0.2, 0.3, 0.4, -0.5),
                         factors=(1.0, 2.0, 3.0, 4.0, 5.0),
                         missing=missing, excursions=excursions,
                         outcome=outcome, observed=observed, input_values=RAW)


def _triple(value):
    return (value, value, value, 0.0, 0.0)


def build_prepared(*, calib_scheme='separated', live_values=(FLIP_VALUE, STEADY_VALUE),
                   new_cohort='新店'):
    train, calibration, replay = [], [], []
    serial = 0
    for shop, count, value in SHOP_SPEC:
        for _ in range(count):
            serial += 1
            # 标签与特征侧别一致：高值为阳性，模型才会给高特征高分。
            train.append(vector(f'T{serial}', shop, 10 + serial,
                                outcome=1 if value >= 0 else 0, values=_triple(value)))
    bing_positive = 0
    for shop in SHOPS:
        for slot in range(3):
            serial += 1
            positive = calib_scheme == 'bing_only' and shop == '丙店' and bing_positive < 2
            if positive:
                bing_positive += 1
            calibration.append(vector(f'C{serial}', shop, 45 + serial,
                                      outcome=1 if positive else 0, values=_triple(-1.0)))
        serial += 1
        high_positive = calib_scheme != 'bing_only' or shop == '丙店'
        calibration.append(vector(f'C{serial}', shop, 46 + serial,
                                  outcome=1 if high_positive else 0, values=_triple(1.0)))
        serial += 1
        replay.append(vector(f'R{serial}', shop, 70 + serial, outcome=0, values=_triple(-1.0)))
        serial += 1
        replay.append(vector(f'R{serial}', shop, 71 + serial,
                             outcome=1 if calib_scheme != 'bing_only' else 0, values=_triple(1.0)))
    live = [vector(f'NEW-{i + 1}', new_cohort, 90 + i, values=_triple(value))
            for i, value in enumerate(live_values)]
    return PreparedRuns(tuple(train), tuple(calibration), tuple(replay), tuple(live))


def checked_live(prepared, stamp=STAMP):
    kernel = fit_model(prepared.train, stamp)
    anchor = prepare_verification(predict(kernel, prepared.calibration + prepared.replay, stamp))
    return tuple(check_point(row, anchor) for row in predict(kernel, prepared.live, stamp))


def test_new_cohort_is_cohort_absent_from_mature_windows():
    prepared = build_prepared()
    history = (prepared.train, prepared.calibration, prepared.replay)
    assert identify_new_cohorts(history, prepared.live) == ('新店',)
    covered = tuple(replace(row, cohort='甲店') for row in prepared.live)
    assert identify_new_cohorts(history, covered) == ()


def test_supporters_follow_first_appearance():
    prepared = build_prepared()
    report = evaluate_borrowed_evidence(prepared, checked_live(prepared), STAMP)
    assert report.supporters == SHOPS
    assert all(tuple(row['撤去门店'] for row in ticket.leave_one_out) == SHOPS
               for ticket in report.tickets)


def test_risk_flip_under_leave_one_out_forces_manual_review():
    prepared = build_prepared()
    baseline = checked_live(prepared)
    base_over = {item.raw.key: item.estimate >= 0.5 for item in baseline}
    report = evaluate_borrowed_evidence(prepared, baseline, STAMP)
    flip_ticket = next(ticket for ticket in report.tickets if ticket.key == 'NEW-1')
    assert base_over['NEW-1'] is True
    assert any(row['二验跨线'] and not row['单类实绩'] for row in flip_ticket.leave_one_out)
    assert report.review_reasons['NEW-1'] == 'BORROW_RISK_FLIPS'
    assert report.review_keys == ('NEW-1',)
    # 同班稳健琴不被拖累。
    steady = next(ticket for ticket in report.tickets if ticket.key == 'NEW-2')
    assert steady.stable and steady.reason == 'BORROW_STABLE'
    assert not any(row['二验跨线'] for row in steady.leave_one_out)


def test_single_class_calibration_after_removing_shop_forces_review():
    prepared = build_prepared(calib_scheme='bing_only')
    # 回放清掉阳性：撤丙店后校准池只剩阴性一类。
    prepared = replace(prepared, replay=tuple(replace(row, outcome=0) for row in prepared.replay))
    report = evaluate_borrowed_evidence(prepared, checked_live(prepared), STAMP)
    by_shop = {row['撤去门店']: row for row in report.tickets[0].leave_one_out}
    assert by_shop['丙店']['单类实绩'] and by_shop['丙店']['阳性实绩'] == 0
    assert not by_shop['甲店']['单类实绩']
    assert sorted(report.review_keys) == ['NEW-1', 'NEW-2']
    assert all(report.review_reasons[key] == 'BORROW_CALIBRATION_SINGLE_CLASS'
               for key in report.review_keys)


def test_no_covered_supporter_means_no_borrow():
    prepared = build_prepared()
    empty = replace(prepared, train=())
    report = evaluate_borrowed_evidence(empty, checked_live(prepared), STAMP)
    assert report.supporters == ()
    assert all(not ticket.stable and ticket.reason == 'BORROW_NO_COVERAGE'
               for ticket in report.tickets)
    assert sorted(report.review_keys) == ['NEW-1', 'NEW-2']
    assert all(ticket.leave_one_out == () for ticket in report.tickets)


def test_manual_review_tickets_never_consume_capacity():
    prepared = build_prepared()
    baseline = checked_live(prepared)
    report = evaluate_borrowed_evidence(prepared, baseline, STAMP)
    assert report.review_keys == ('NEW-1',)
    plan = plan_jobs(baseline, (), 30, 'balanced', report.review_keys, report.review_reasons)
    review_jobs = [job for job in plan.jobs if job.state == '人工判读']
    assert {job.key for job in review_jobs} == {'NEW-1'}
    assert all(job.reason == 'BORROW_RISK_FLIPS' for job in review_jobs)
    used = sum(job.cost for job in plan.jobs if job.state == '已分派')
    assert plan.balance + used == plan.capacity


def test_hard_suspend_rule_precedes_borrowing():
    prepared = build_prepared()
    baseline = checked_live(prepared)
    report = evaluate_borrowed_evidence(prepared, baseline, STAMP)
    # wear_grade=8、photos=4 命中 MISSING_DETAIL 硬暂停，优先于借证转人工。
    suspended_raw = replace(baseline[0].raw, input_values=(8, 3, 120.0, 4, 105.0, 20.0))
    assessment = Assessment(suspended_raw, 0.9, None, None, False)
    job = recommend(assessment, (), Policy.select(12, 'balanced'),
                    report.review_keys, report.review_reasons)
    assert job.state == '暂停' and job.reason == 'MISSING_DETAIL'


def test_insufficient_training_after_removing_shop_forces_review():
    # 丙店只贡献 7 条训练样本，撤去后若剩余不足 8 条则无法建模，转人工而非抛错。
    prepared = build_prepared()
    thin = replace(prepared, train=tuple(row for row in prepared.train if row.cohort != '丙店')
                   + tuple(row for row in prepared.train if row.cohort == '丙店')[:7])
    # 构造一个总训练量很小、撤店即跌破 8 条的场景。
    tiny = replace(thin, train=tuple(thin.train[:9]))
    report = evaluate_borrowed_evidence(tiny, checked_live(prepared), STAMP)
    assert all(not ticket.stable for ticket in report.tickets)
    assert sorted(report.review_keys) == ['NEW-1', 'NEW-2']
    assert all(any(row['单类实绩'] for row in ticket.leave_one_out)
               for ticket in report.tickets)


def test_evidence_rows_are_keyed_by_ticket():
    prepared = build_prepared()
    report = evaluate_borrowed_evidence(prepared, checked_live(prepared), STAMP)
    rows = report.evidence_rows()
    assert {row['单号'] for row in rows} == {'NEW-1', 'NEW-2'}
    by_key = {row['单号']: row for row in rows}
    assert by_key['NEW-1']['留一检验'] == '转人工'
    assert by_key['NEW-2']['留一检验'] == '稳健'
    assert all(row['供证店数'] == len(SHOPS) for row in rows)
