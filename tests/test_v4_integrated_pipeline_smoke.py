import asyncio
import shlex
from pathlib import Path
import pytest
from tools.run_vst_session import build_parser, validate_shark_startup
from quantum_edge_core.market_data.warm_start import run_warm_start


def test_systemd_shark_startup_allows_seven_pairs_and_fourteen_legs():
    unit=Path('deploy/systemd/user/qe-vst-soak.service').read_text().replace('\\\n',' ')
    command=unit.split('ExecStart=',1)[1].split('\n',1)[0]
    args=build_parser().parse_args(shlex.split(command)[4:])
    symbols=tuple(args.symbols.split(','))
    validate_shark_startup(args,symbols)
    assert args.max_open_legs==14 and args.pair_capital_budget_vst==1000
    args.max_open_legs=15
    with pytest.raises(ValueError): validate_shark_startup(args,symbols)
    args.max_open_legs=6
    validate_shark_startup(args,('BNBUSDT','LINKUSDT','SUIUSDT'))
    with pytest.raises(ValueError): validate_shark_startup(args,())
    with pytest.raises(ValueError): validate_shark_startup(args,('FAKEUSDT',))


def test_warm_start_logs_provider_error_without_network(caplog):
    async def fetch(*args): raise ValueError('provider code 12345')
    with pytest.raises(ValueError): asyncio.run(run_warm_start('AAVEUSDT',fetcher=fetch))
    assert 'AAVEUSDT' in caplog.text and 'provider code 12345' in caplog.text


def test_codex_models_inherit_unless_explicit_and_unit_is_terra():
    from tools.run_vst_session import _session_model_fields
    parser=build_parser()
    args=parser.parse_args(['--transport','codex-direct','--model','gpt-6.1-terra'])
    assert args.tier2_model==args.tier2_escalation_model=='gpt-6.1-terra'
    assert _session_model_fields(args)['tier2_escalation_model']=='gpt-6.1-terra'
    explicit=parser.parse_args(['--transport','codex-direct','--model','gpt-6.1-terra','--tier2-escalation-model','alternate'])
    assert explicit.tier2_escalation_model=='alternate'
    unit=Path('deploy/systemd/user/qe-vst-soak.service').read_text()
    assert '--transport codex-direct' in unit and '--tier2-escalation-model gpt-6.1-terra' in unit
    assert '--transport agy-direct' not in unit
    script=Path('deploy/scripts/start_local_llm.sh').read_text()
    assert '--ctx-size 16384' in script and '--parallel 1' in script
    assert '--cache-type-k q8_0' in script and '--cache-type-v q8_0' in script
