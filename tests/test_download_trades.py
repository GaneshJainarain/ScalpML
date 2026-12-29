"""The downloader spends real money, so its safety rules are tested with a fake Databento."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import databento_dbn as dbn
import pandas as pd
import pytest

import scripts.download_trades as d

T0 = pd.Timestamp("2025-06-02 14:00", tz="UTC")
META = bytes(dbn.Metadata(dataset="GLBX.MDP3", start=0, stype_in=dbn.SType.CONTINUOUS, stype_out=dbn.SType.INSTRUMENT_ID,
                          schema=dbn.Schema.TRADES, symbols=["MES.v.0"], partial=[], not_found=[], mappings=[]).encode())


def test_windows_join_and_cover_every_touch():
    m = lambda n: T0 + pd.Timedelta(minutes=n)
    assert d.touch_windows([m(20), m(5), m(8)]) == [[m(0), m(8)], [m(15), m(20)]]


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """30 touches an hour apart. Each 5-minute window holds one 50-lot trade."""
    times = pd.Series([T0 + pd.Timedelta(hours=n) for n in range(30)])
    s = SimpleNamespace(bought=[], size=50, fail_at=None, answer="yes")

    def get_range(start, path, **_):
        if s.fail_at == len(s.bought):
            s.fail_at = None
            raise ConnectionError("dropped")
        s.bought.append(start)
        t = pd.Timestamp(start).value
        path.write_bytes(META + bytes(dbn.TradeMsg(publisher_id=1, instrument_id=5, ts_event=t, price=6000 * 10**9, size=s.size,
                                                   action=dbn.Action.TRADE, side=dbn.Side.BID, depth=0, ts_recv=t)))

    s.client = mock.MagicMock()
    s.client.metadata.get_cost.return_value = 0.01
    s.client.timeseries.get_range.side_effect = get_range
    index = pd.date_range(T0 - pd.Timedelta(hours=1), periods=2000, freq="min")
    monkeypatch.setattr(d, "FOLDER", tmp_path / "trades")
    monkeypatch.setattr(d, "CALLS_PER_SECOND", 10_000)
    monkeypatch.setattr(d, "load_touches", lambda: None)
    monkeypatch.setattr(d, "split_holdout", lambda _: (pd.DataFrame({"time_utc": times}), pd.DataFrame({"time_utc": [T0 + pd.Timedelta(days=9)]})))
    monkeypatch.setattr(d, "load_1m", lambda: pd.DataFrame({"volume": 10}, index=index))
    monkeypatch.setattr(d, "getpass", lambda _: "secret-key")
    monkeypatch.setattr(d.db, "Historical", lambda _: s.client)
    monkeypatch.setattr("builtins.input", lambda _: s.answer)
    return s


def test_no_means_no(shop, capsys):
    shop.answer = "no"
    d.main()
    assert shop.bought == [] and "$0.30" in capsys.readouterr().out


def test_buys_each_window_once_and_never_saves_the_key(shop):
    d.main()
    d.main()
    assert len(shop.bought) == len(set(shop.bought)) == 30
    assert not any(b"secret-key" in f.read_bytes() for f in d.FOLDER.iterdir())


def test_stops_after_20_if_the_data_looks_wrong(shop):
    shop.size = 10
    d.main()
    assert len(shop.bought) == d.CHECK_FIRST


def test_resumes_after_a_dropped_connection(shop):
    shop.fail_at = 25
    with pytest.raises(ConnectionError):
        d.main()
    d.main()
    assert len(shop.bought) == len(set(shop.bought)) == 30


def test_stops_at_the_spending_limit(shop, monkeypatch):
    monkeypatch.setattr(d, "PRICE_PER_BYTE", 1 / 48)  # one trade is 48 bytes, so each window costs $1
    monkeypatch.setattr(d, "MAX_SPEND", 22)
    monkeypatch.setattr(d, "ThreadPoolExecutor", lambda _: ThreadPoolExecutor(1))
    with pytest.raises(SystemExit):
        d.main()
    assert 22 <= len(shop.bought) < 30
    bought = len(shop.bought)
    with pytest.raises(SystemExit):  # running again must not start a fresh allowance
        d.main()
    assert len(shop.bought) == bought


def test_waits_when_told_too_many_requests(monkeypatch):
    waits, replies = [], [d.db.BentoClientError(http_status=429, headers={"Retry-After": "3"}), "ok"]
    monkeypatch.setattr(d.time, "sleep", waits.append)

    def call():
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    assert d.polite(call, d.Throttle(10_000)) == "ok" and 3.0 in waits
