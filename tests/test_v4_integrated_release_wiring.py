"""Cross-wave runner, model and deployment contracts; no providers or services."""
from pathlib import Path
import ast
import shlex
from tools.run_vst_session import build_parser
from quantum_edge_core.market_data.config import CANONICAL_7_SYMBOLS
from quantum_edge_core.lock_bot.ddn import LockDDNConfig


def test_runner_systemd_canonical_universe_r_budget_and_shm_first():
    defaults=build_parser().parse_args([])
    assert defaults.symbols.split(',')==list(CANONICAL_7_SYMBOLS)
    assert str(defaults.shm_dir)=='/dev/shm/quantumedge'
    text=Path('deploy/systemd/user/qe-vst-soak.service').read_text().replace('\\\n',' ')
    command=text.split('ExecStart=',1)[1].split('\n',1)[0]
    args=build_parser().parse_args(shlex.split(command)[4:])
    assert args.live_vst and args.mode=='event-driven' and args.trading_style=='shark-lock-ddn'
    assert args.symbols==defaults.symbols and args.shm_dir==defaults.shm_dir
    assert args.pair_capital_budget_vst==1000 and args.risk_per_trade_r_pct==.02
    assert args.max_effective_leverage_per_pair==4 and args.max_pair_loss_vst==50
    assert 'Environment=REAL_TRADING=false' in text
    hub=Path('deploy/systemd/user/qe-market-hub.service').read_text()
    assert 'MARKET_DATA_SYMBOLS='+defaults.symbols in hub
    cfg=LockDDNConfig()
    assert not cfg.allow_blind_single_leg_auto_hedge and cfg.enable_autonomous_profit_trim


def test_forecast_removal_preserves_wave2_feature_and_warm_aci_api():
    from quantum_edge_ml.forecasting.pipeline import ForecastPipeline, ForecastModelCache
    assert callable(ForecastPipeline.build_causal_features)
    assert callable(ForecastPipeline.fit_from_ohlcv)
    assert callable(ForecastModelCache.get_or_fit)
    assert not Path('src/quantum_edge_ml/forecasting/tsfm_shadow.py').exists()
    ast.parse(Path('src/quantum_edge_ml/forecasting/pipeline.py').read_text())
