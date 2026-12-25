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


def test_extension_overloads_keep_each_call_form_and_reject_partial_evidence():
    catalog = runpy.run_path(str(_DOCS / '_api_catalog.py'))
    overloads = catalog['_overloads']

    class Descriptor:
        def __get__(self, instance, owner):
            return self

    method = Descriptor()
    method.__doc__ = ('Declaration:\nVarHolder* f(VarHolder* q, VarHolder* k, double scale=0.0)\n'
                      'Declaration:\nVarHolder* f_(VarHolder* q, VarHolder* k, VarHolder* mask)')
    assert overloads(method, 'jittor.Var', 'f') == ['(k, scale=0.0)', '(k, mask)']
    method.__doc__ += '\nDeclaration:\nvoid unknown(int axis=DEFAULT_AXIS)'
    assert overloads(method, 'jittor.Var', 'f') == []


def test_public_extension_constructors_are_selected_by_identity():
    from types import SimpleNamespace

    extension = runpy.run_path(str(_DOCS / '_api_catalog.py'))['_extension_signature']
    generator = type('Generator', (), {})
    core = SimpleNamespace(Generator=generator)
    assert extension(generator, 'jittor', 'Generator', core) == '(device="cpu", /)'
    assert extension(type('Generator', (), {}), 'jittor', 'Generator', core) == '(...)'
    assert extension(RuntimeError, 'jittor', 'JittorError', core) == '(*args)'


@pytest.mark.parametrize('arg', ['NanoVector axes=NanoVector()',
                                 'const vector<VarHolder*>& axes=vector<VarHolder*>()',
                                 'vector<VarHolder*>&& axes={}'])
def test_empty_vector_defaults_use_python_sequences(arg):
    parse = runpy.run_path(str(_DOCS / '_api_catalog.py'))['_declaration_signature']
    assert parse('Declaration:\nvoid f(' + arg + ')', bound=False) == '(axes=())'
    assert parse('Declaration:\nvoid f(int axes={})', bound=False) is None


def test_each_rendered_export_needs_its_own_guidance():
    missing = runpy.run_path(str(_DOCS.parent / 'tools/docs/check_build.py'))['_missing_api_guidance']
    rendered = (
        '<div id="torch.a"><p>Summary</p><p class="api-sources"><a href="https://github.com/">Source</a></p></div>'
        '<div id="torch.b"><details class="api-details" data-api="torch.b">Result</details></div>'
        '<dt id="jittor.c"></dt><dd><details class="api-example" data-api="jittor.c">Example</details></dd>'
        '<div id="jittor.d"><p class="api-sources"><a href="reference/d.en.html">Parameters</a></p></div>'
        '<div id="jittor.e"><details class="api-details" data-api="jittor.b">Result</details></div>'
    )
    assert list(missing(rendered)) == ['torch.a', 'jittor.e']


def test_call_forms_stay_with_the_named_export(tmp_path):
    signatures = {'torch.rand': '(*args, **kwargs)', 'torch.alias': '(*args, **kwargs)'}
    table = _table(tmp_path, [
        'torch.rand\t@return\t随机张量。\tRandom tensor.',
        'torch.rand\t@call\ttorch.rand(2, 3)\ttorch.rand(2, 3)',
    ])
    entries = _load(table, signatures, [list(signatures)])
    assert entries['torch.rand'][3] == 'torch.rand(2, 3)'
    assert entries['torch.alias'][3] is None
    assert entries['torch.rand'][:3] == entries['torch.alias'][:3]


@pytest.mark.parametrize('zh, en', [
    ('x.t_()', 'x.t_(0)'),
    ('x.t()', 'x.t()'),
    ('x.t_', 'x.t_'),
])
def test_reject_mismatched_method_calls(tmp_path, zh, en):
    table = _table(tmp_path, [
        'torch.Tensor.t_\t@return\t转置。\tTranspose.',
        f'torch.Tensor.t_\t@call\t{zh}\t{en}',
    ])
    with pytest.raises(ValueError, match='call form'):
        _load(table, {'torch.Tensor.t_': '(self, *args, **kwargs)'}, [])
