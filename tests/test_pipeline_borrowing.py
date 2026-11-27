import copy

from instrumentdesk.entry import app
from instrumentdesk.pipeline import execute, open_fixture, preview

ROUTE = '/api/instrumentdesk'


def _extra_new_store_ticket(key, **overrides):
    base = copy.deepcopy(next(row for row in open_fixture()['records'] if row['key'] == 'IN-1255'))
    base['key'] = key
    base.update(overrides)
    return base


def test_preset_new_store_borrows_and_reaches_bench():
    out = preview()
    ticket = next(row for row in out['rows'] if row['zone'] == '临时接管区')
    assert ticket['state'] == '已分派' and ticket['cost'] == 2
    borrow = ticket['borrowed']
    assert borrow is not None and borrow['留一检验'] == '稳健'
    assert len(borrow['供证门店']) == 3 and len(borrow['留一明细']) == 3
    # 新店自身不在任何供证门店里，防止样本泄漏。
    assert '临时接管区' not in borrow['供证门店']
    plan = out['sections'][6]
    destination = [row for row in plan['operating_rows']
                   if row.get('关联单据') == ticket['key']]
    assert destination and all(row['寄卖点'] == '临时接管区' for row in destination)


def test_borrowed_review_ticket_skips_capacity_but_classmates_keep_moving():
    doc = open_fixture()
    # 该配置在撤去键盘店后二验跨线，借证转人工。
    extra = _extra_new_store_ticket('IN-BORROW-FLIP', wear_grade=9, repair_count=8,
                                    setup_age=200, photos=10, price_index=150, play_log=2)
    out = execute(doc['records'] + [extra], 12, 'balanced', as_of=doc['as_of'])
    flipped = next(row for row in out['rows'] if row['key'] == 'IN-BORROW-FLIP')
    assert flipped['state'] == '人工判读'
    assert flipped['reason'] in {'BORROW_RISK_FLIPS', 'OUT_OF_REFERENCE'}
    assert any(item['二验跨线'] for item in flipped['borrowed']['留一明细'])
    # 转人工不占工位。
    used = sum(row['cost'] for row in out['rows'] if row['state'] == '已分派')
    balance = next(item['value'] for item in out['metrics'] if item['label'] == '额度结余')
    assert used + balance == out['capacity']
    # 同店借证稳健的 IN-1255 仍正常分派，不被拖累。
    mate = next(row for row in out['rows'] if row['key'] == 'IN-1255')
    assert mate['state'] == '已分派' and mate['borrowed']['留一检验'] == '稳健'


def test_suspended_ticket_keeps_hard_rule_and_avoids_bench():
    out = preview()
    suspended = next(row for row in out['rows'] if row['state'] == '暂停')
    assert suspended['reason'] == 'MISSING_DETAIL'
    bench = out['sections'][6]['operating_rows']
    booked = [row for row in bench
              if row.get('关联单据') == suspended['key'] and row.get('上琴台分钟') is not None]
    assert booked == []


def test_stage_five_exposes_borrowed_evidence_table():
    out = preview()
    stage = out['sections'][5]
    assert any('新店借证' in row for row in stage['records'])
    detail = next(row for row in stage['records'] if row.get('单号') == 'IN-1255')
    assert detail['留一检验'] == '稳健' and detail['供证店数'] == 3


def test_overview_payload_contains_borrowed_block_per_new_store_row():
    payload = app.test_client().get(ROUTE + '/overview').get_json()
    new_store = [row for row in payload['rows'] if row['borrowed']]
    assert new_store and all(set(row['borrowed']) >= {
        '新店分组', '供证门店', '借证估计', '留一检验', '处置原因', '留一明细'} for row in new_store)
    # 非新店琴没有借证块。
    assert all(row['borrowed'] is None for row in payload['rows'] if row['zone'] != '临时接管区')


def test_borrowing_is_order_independent_and_reproducible():
    doc = open_fixture()
    forward = execute(doc['records'], 12, 'balanced', as_of=doc['as_of'])
    backward = execute(list(reversed(doc['records'])), 12, 'balanced', as_of=doc['as_of'])
    keys = lambda out: {row['key']: row['borrowed'] for row in out['rows'] if row['borrowed']}
    assert keys(forward) == keys(backward)
