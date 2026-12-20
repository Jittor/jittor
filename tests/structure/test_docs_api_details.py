"""Check paired API descriptions without importing a compute backend or Sphinx."""

import runpy
from pathlib import Path

import pytest


_DOCS = Path(__file__).resolve().parents[2] / 'docs'
_load = runpy.run_path(str(_DOCS / '_api_details.py'))['load_details']


def _table(tmp_path, rows):
    path = tmp_path / 'details.tsv'
    path.write_text('names\tfield\tzh\ten\n' + '\n'.join(rows), encoding='utf-8')
    return path


def test_descriptions_follow_signature_order_and_verified_aliases(tmp_path):
    table = _table(tmp_path, [
        'a.sum\tkeepdim\t保留轴。\tKeep the axis.',
        'a.sum\t@return\t返回和。\tReturn the sum.',
        'a.sum\tdim\t归约轴。\tAxis to reduce.',
        'b.sum\t@return\t求所有元素的和。\tSum all elements.',
    ])
    signature = '(self, dim: int, /, *args, keepdim=False, **kwargs)'
    signatures = {'a.sum': signature, 'a.total': signature, 'b.sum': '(...)', 'b.total': signature}
    rows = _load(table, signatures, [['a.sum', 'a.total']])
    assert [name for name, _ in rows['a.total'][0]] == ['dim', 'keepdim']
    assert rows['a.total'] == rows['a.sum']
    assert rows['b.sum'][1][1] == 'Sum all elements.'
    assert 'b.total' not in rows


@pytest.mark.parametrize('row', [
    'x.f\tdim\t轴。\t',
    'x.f\t@return\t值。\tValue.',
    'x.f\taxis\t轴。\tAxis.',
    'unknown\tdim\t轴。\tAxis.',
])
def test_reject_missing_translations_duplicates_and_stale_parameters(tmp_path, row):
    table = _table(tmp_path, ['x.f\t@return\t结果。\tResult.', row])
    with pytest.raises(ValueError):
        _load(table, {'x.f': '(dim)'}, [])


def test_distinct_descriptions_never_spread_to_an_alias(tmp_path):
    table = _table(tmp_path, [
        'a.f\t@return\t原始接口。\tOriginal interface.',
        'a.g\t@return\t兼容接口。\tCompatibility interface.',
    ])
    signatures = {name: '()' for name in ['a.f', 'a.g', 'a.h']}
    rows = _load(table, signatures, [list(signatures)])
    assert set(rows) == {'a.f', 'a.g'}


def test_output_requires_both_languages_and_the_corresponding_text(tmp_path):
    check = runpy.run_path(str(_DOCS.parent / 'tools/docs/check_build.py'))['_check_api_details']
    api = tmp_path / 'api'
    api.mkdir()
    (api / 'details.tsv').write_text('names\tfield\tzh\ten\nx.f\t@return\t结果。\tResult.\n',
                                   encoding='utf-8')
    markup = '<div id="x.f"><details class="api-details" data-api="x.f">{}</details></div>'
    (api / 'core.html').write_text(markup.format('结果。'), encoding='utf-8')
    assert check(tmp_path, api)
    translated = api / 'core.en.html'
    translated.write_text(markup.format('结果。'), encoding='utf-8')
    assert check(tmp_path, api)
    translated.write_text(markup.format('Result.'), encoding='utf-8')
    assert not check(tmp_path, api)
    translated.write_text(markup.format('Result.') * 2, encoding='utf-8')
    assert check(tmp_path, api)


@pytest.mark.parametrize('declaration, bound, expected', [
    ('void gc_all()', False, '()'),
    ('void sync_all(bool device_sync=false)', False, '(device_sync=False)'),
    ('VarHolder* mapped_softmax(VarHolder* x, int dim=-1)', False, '(x, dim=-1)'),
    ('VarHolder* mapped_softmax(VarHolder* x, int dim=-1)', True, '(dim=-1)'),
    ('PyObject* dlpack(PyObject* stream=nullptr)', True, '(stream=None)'),
    ('vector<Maybe<VarHolder>> _grad_optional(\n    VarHolder* loss,\n'
     '    const vector<VarHolder*>& targets, bool retain_graph=true\n)',
     False, '(loss, targets, retain_graph=True)'),
    ('void f(int axis=DEFAULT_AXIS)', False, None),
    ('void f(int x)\nDeclaration:\nvoid f()', False, None),
    ('void f(int class)', False, None),
    ('void f(int count=make_count())', False, None),
])
def test_single_pyjt_declaration(declaration, bound, expected):
    parse = runpy.run_path(str(_DOCS / '_api_catalog.py'))['_declaration_signature']
    assert parse('Document:\nExample text\nDeclaration:\n' + declaration, bound=bound) == expected
