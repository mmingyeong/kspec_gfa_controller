# tests/test_gfa_actions.py
import os
from unittest.mock import AsyncMock, Mock
import numpy as np
from astropy.io import fits
from astropy.table import Table
from kspec_gfa_controller.gfa_img import GFAImage
from pathlib import Path

import pytest


# -------------------------
# Minimal fakes
# -------------------------
class FakeLogger:
    def __init__(self):
        self.logs = []

    def info(self, m):
        self.logs.append(("info", str(m)))

    def debug(self, m):
        self.logs.append(("debug", str(m)))

    def warning(self, m):
        self.logs.append(("warning", str(m)))

    def exception(self, m):
        self.error(m)

    def error(self, m):
        self.logs.append(("error", str(m)))


class FakeController:
    def __init__(self, grabone_result=None):
        self._grabone_result = grabone_result if grabone_result is not None else []
        self.grabone_calls = []
        self.grab_calls = []
        self.ping_calls = []
        self.status_called = 0
        self.cam_params_calls = []

        self.open_all_called = 0
        self.close_all_called = 0

    async def open_all_cameras(self):
        self.open_all_called += 1
        return None

    async def close_all_cameras(self):
        self.close_all_called += 1
        return None

    async def grabone(self, **kwargs):
        self.grabone_calls.append(kwargs)
        cam = kwargs["CamNum"]
        return dict(
            cam_num=cam,
            serial=f"S{cam}",
            timeout=cam in self._grabone_result,
            image=np.random.default_rng(cam).normal(100, 5, (32, 32)),
        )

    async def grab(self, CamNum, ExpTime, Binning, **kwargs):
        self.grab_calls.append((CamNum, ExpTime, Binning, kwargs))
        return []

    def status(self):
        self.status_called += 1
        return {"Cam1": True, "Cam2": False}

    def ping(self, cam_id):
        self.ping_calls.append(cam_id)

    def cam_params(self, cam_id):
        self.cam_params_calls.append(cam_id)
        return {"mock": cam_id}


class FakeAstrometry:
    """
    최신 gfa_actions.py 기준:
    - set_subprocess_env(clean_env) 호출됨
    - ensure_astrometry_ready() 있으면 그걸 사용
    - guiding() 마지막에 clear_raw_files() 호출
    """

    def __init__(self, ensure_outputs=None):
        self.subprocess_env_set = None
        self.ensure_called = 0
        self.preproc_called = 0
        self.clear_raw_called = 0
        self._ensure_outputs = (
            ensure_outputs
            if ensure_outputs is not None
            else [
                "/tmp/astro_1.fits",
                "/tmp/astro_2.fits",
            ]
        )

    def set_subprocess_env(self, env: dict):
        self.subprocess_env_set = env

    def ensure_astrometry_ready(self):
        self.ensure_called += 1
        return list(self._ensure_outputs)

    # fallback 경로용(혹시 ensure_astrometry_ready가 없을 때)
    def preproc(self):
        self.preproc_called += 1

    def clear_raw_files(self):
        self.clear_raw_called += 1


class FakeGuider:
    def __init__(self, fdx=1.0, fdy=2.0, fwhm=3.0):
        self._ret = (fdx, fdy, fwhm)
        self.exe_called = 0

    def exe_cal(self):
        self.exe_called += 1
        return self._ret


class FakeEnv:
    def __init__(
        self, camera_ids=(1, 2, 3), controller=None, astrometry=None, guider=None
    ):
        self.logger = FakeLogger()
        self.camera_ids = list(camera_ids)
        self.controller = controller if controller is not None else FakeController()
        self.astrometry = astrometry if astrometry is not None else FakeAstrometry()
        self.guider = guider if guider is not None else FakeGuider()
        self.shutdown_called = 0

    def shutdown(self):
        self.shutdown_called += 1


# -------------------------
# Import helper (핵심)
# -------------------------
@pytest.fixture
def ga_module():
    from kspec_gfa_controller import gfa_actions

    return gfa_actions


@pytest.fixture
def actions(ga_module, tmp_path):
    env = FakeEnv()
    env.save_root = tmp_path
    env.controller.img_class = GFAImage(logger=env.logger)
    env.astrometry.inpar = {
        "pointing_filter": {
            "min_valid_images": 1,
            "min_std_bg": 0.1,
            "min_peaks": 1,
            "min_brightest_flux": 10,
            "dao": {"fwhm": 3, "sigma_threshold": 5},
        }
    }
    return ga_module.GFAActions(env=env)


def test_init_env_none_uses_create_environment(monkeypatch, ga_module):
    calls = []

    def fake_create_environment(*, role, save_root):
        calls.append(role)
        return FakeEnv()

    monkeypatch.setattr(ga_module, "create_environment", fake_create_environment)
    act = ga_module.GFAActions(env=None)

    assert isinstance(act.env, FakeEnv)
    assert calls == ["plate"]


# -------------------------
# Basic unit: response shape
# -------------------------
def test_generate_response(actions):
    r = actions._generate_response("success", "ok", a=1, b="x")
    assert r["status"] == "success"
    assert r["message"] == "ok"
    assert r["a"] == 1
    assert r["b"] == "x"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cams,expected,timeouts",
    [
        (1, [1], []),
        (1, [1], [1]),
        (0, [1, 2, 3], [1, 3]),
        ([2, 3], [2, 3], []),
    ],
)
async def test_grab(actions, cams, expected, timeouts):
    cam = actions.env.controller
    cam._grabone_result = timeouts
    result = await actions.grab(CamNum=cams, ExpTime=2, packet_size=1500, cam_ipd=50)
    assert result["status"] == "success", result
    assert [c["CamNum"] for c in cam.grabone_calls] == expected
    assert all(
        c["packet_size"] == 1500 and c["ipd"] == 50 and not c["save"]
        for c in cam.grabone_calls
    )
    assert cam.open_all_called == cam.close_all_called == 1
    assert len(result["grab_files"]) == len(expected) - len(timeouts)
    assert ("Timeout" in result["message"]) == bool(timeouts)
    if timeouts:
        assert str(timeouts) in result["message"]
    for path in result["grab_files"]:
        assert path.endswith("_exp2s.fits")
        assert fits.getdata(path).shape == (32, 32)


@pytest.mark.asyncio
async def test_combined_grab(actions, tmp_path):
    dest = tmp_path / "custom"
    result = await actions.grab(CamNum=2, ExpNum=2, ExpTime=3, path=str(dest))
    assert result["save_path"] == str(dest)
    (path,) = result["grab_files"]
    assert path.endswith("_S2_combined.fits")
    assert fits.getheader(path)["EXPTIME"] == 6
    assert fits.getheader(path)["NCOMB"] == 2
    assert fits.getheader(path)["COMBINE"] == "SIGMA_MEAN"
    assert len(actions.env.controller.grabone_calls) == 2


@pytest.mark.asyncio
async def test_invalid_grab(actions):
    for params in (dict(ExpTime=11), dict(ExpNum=0)):
        with pytest.raises(ValueError):
            await actions.grab(**params)
    assert (await actions.grab(CamNum="invalid"))["status"] == "error"
    with pytest.raises(ValueError):
        await actions.guiding(MaxGrabRetry=0)


@pytest.fixture
def detected(monkeypatch, ga_module):
    def finder(**kwargs):
        return lambda data: Table({"flux": [np.nan, 123.0]})

    monkeypatch.setattr(ga_module, "DAOStarFinder", finder)


@pytest.mark.asyncio
@pytest.mark.parametrize("save", [True, False])
async def test_guiding(actions, detected, save):
    r = await actions.guiding(SaveGrabRaw=save)
    assert r["status"] == "success", r
    assert (r["fdx"], r["fdy"], r["fwhm"]) == (1, 2, 3)
    assert r["filter_result"]["n_passed"] == 3
    assert len(list(Path(r["save_path"]).glob("*.fits"))) == (3 if save else 0)
    ast = actions.env.astrometry
    assert ast.ensure_called == 1 and ast.clear_raw_called == 2
    assert ast.subprocess_env_set is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("seeing,status", [("bad", "success"), (np.nan, "warning")])
async def test_guiding_invalid_seeing(actions, detected, seeing, status):
    actions.env.guider = FakeGuider(fwhm=seeing)
    r = await actions.guiding()
    assert r["status"] == status
    if status == "success":
        assert r["fwhm"] == 0
    else:
        assert np.isnan(r["fwhm"])


@pytest.mark.asyncio
async def test_guiding_retry_limit(actions, detected):
    actions.env.astrometry.inpar["pointing_filter"]["min_valid_images"] = 4
    r = await actions.guiding(MaxGrabRetry=2)
    assert r["status"] == "error"
    assert actions.env.controller.close_all_called == 2
    assert actions.env.guider.exe_called == 0


@pytest.mark.asyncio
async def test_grab_failure(actions):
    actions.env.controller.grabone = AsyncMock(side_effect=RuntimeError("offline"))
    r = await actions.guiding()
    assert r["status"] == "error"
    assert actions.env.controller.close_all_called == 1


@pytest.mark.asyncio
async def test_close_failure(actions, detected):
    actions.env.controller.close_all_cameras = AsyncMock(
        side_effect=RuntimeError("busy")
    )
    assert (await actions.guiding())["status"] == "success"
    assert any(
        level == "warning" and "busy" in msg for level, msg in actions.env.logger.logs
    )


@pytest.fixture
def raw(actions, tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    path = folder / "image.fits"
    fits.writeto(path, np.arange(100).reshape(10, 10))
    return path


@pytest.mark.asyncio
@pytest.mark.parametrize("save", [True, False])
async def test_pointing(actions, raw, detected, save):
    astro = raw.parent.parent / "astro_1.fits"
    fits.writeto(astro, np.ones((3, 3)), fits.Header({"CRVAL1": 12.5, "CRVAL2": -20.0}))
    actions.env.astrometry._ensure_outputs = [astro, astro.with_name("missing.fits")]
    r = await actions.pointing("12", "-20", SaveGrabRaw=save)
    assert r["status"] == "success", r
    assert r["images"] == ["astro_1.fits", "missing.fits"]
    np.testing.assert_equal(r["crval1"], [12.5, np.nan])
    np.testing.assert_equal(r["crval2"], [-20.0, np.nan])
    assert (Path(r["save_path"]) / raw.name).exists() == save


@pytest.mark.asyncio
async def test_pointing_empty_outputs(actions, raw, detected):
    actions.env.astrometry._ensure_outputs = []
    r = await actions.pointing("1", "2")
    assert r["status"] == "error"
    assert r["images"] == r["crval1"] == r["crval2"] == []


@pytest.mark.asyncio
async def test_pointing_empty_raw(actions):
    r = await actions.pointing("1", "2", MaxGrabRetry=2)
    assert r["status"] == "error" and "retries=2" in r["message"]
    assert actions.env.astrometry.ensure_called == 0


@pytest.mark.asyncio
async def test_solver_errors(actions, raw, detected):
    actions.env.astrometry.ensure_astrometry_ready = Mock(
        side_effect=RuntimeError("solver")
    )
    for r in (await actions.pointing("1", "2"), await actions.guiding()):
        assert r["status"] == "error" and "solver" in r["message"]


def test_rejected_images(actions, raw, tmp_path):
    rejected = tmp_path / "rejected"
    for data in (np.ones((3, 3)), np.full((4, 4), np.nan), np.ones(3)):
        fits.writeto(raw, data, overwrite=True)
        r = actions._filter_pointing_raw_images(raw.parent, rejected)
        assert r["n_failed"] == 1 and not raw.exists()
    assert len(list(rejected.glob("*.fits"))) == 3


def test_status_success(actions):
    r = actions.status()
    assert r["status"] == "success"
    assert isinstance(r["message"], dict)
    assert "Cam1" in r["message"]


def test_status_error(actions):
    def boom():
        raise RuntimeError("status failed")

    actions.env.controller.status = boom  # type: ignore
    r = actions.status()
    assert r["status"] == "error"


def test_ping_all_and_single(actions):
    r = actions.ping(CamNum=0)
    assert r["status"] == "success"
    assert actions.env.controller.ping_calls == actions.env.camera_ids

    actions.env.controller.ping_calls.clear()
    r = actions.ping(CamNum=2)
    assert r["status"] == "success"
    assert actions.env.controller.ping_calls == [2]


def test_ping_error(actions):
    def boom(cam_id):
        raise RuntimeError("ping failed")

    actions.env.controller.ping = boom  # type: ignore
    r = actions.ping(CamNum=2)
    assert r["status"] == "error"
    assert "ping failed" in r["message"].lower()


def test_cam_params_all_and_single(actions):
    r = actions.cam_params(CamNum=0)
    assert r["status"] == "success"
    assert "Cam1" in r["message"]

    r = actions.cam_params(CamNum=2)
    assert r["status"] == "success"
    assert "Cam2" in r["message"]


def test_cam_params_error(actions):
    def boom(cam_id):
        raise RuntimeError("params failed")

    actions.env.controller.cam_params = boom  # type: ignore
    r = actions.cam_params(CamNum=0)
    assert r["status"] == "error"
    assert "params failed" in r["message"].lower()


def test_shutdown_calls_env_shutdown_and_logs(actions):
    actions.shutdown()
    assert actions.env.shutdown_called == 1
    assert any(
        lvl == "info" and "shutdown complete" in msg.lower()
        for (lvl, msg) in actions.env.logger.logs
    )


# ---- 추가 테스트들: coverage holes 채우기 ----


def test_make_clean_subprocess_env_strips_pythonhome_pythonpath_and_prepends_pybin(
    ga_module, monkeypatch, tmp_path
):
    # env에 문제되는 변수 넣기
    monkeypatch.setenv("PYTHONHOME", "/bad/home")
    monkeypatch.setenv("PYTHONPATH", "/bad/path")
    monkeypatch.setenv("PATH", "/usr/bin")

    # os.sys.executable 기반으로 pybin이 앞에 붙는지 확인
    fake_py = tmp_path / "bin" / "python"
    fake_py.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(ga_module.os.sys, "executable", str(fake_py), raising=True)

    env = ga_module._make_clean_subprocess_env()
    assert "PYTHONHOME" not in env
    assert "PYTHONPATH" not in env
    assert env["PATH"].split(os.pathsep)[0] == str(fake_py.parent)


def test_apply_clean_env_to_astrometry_when_setter_missing_does_not_crash(ga_module):
    # astrometry에 set_subprocess_env가 없어도 조용히 통과해야 함
    class AstNoSetter:
        pass

    env = FakeEnv(astrometry=AstNoSetter())
    act = ga_module.GFAActions(env=env)
    act._apply_clean_env_to_astrometry()  # should not raise


def test_ensure_astrometry_outputs_ready_raises_when_no_astrometry(ga_module):
    class EnvNoAst:
        def __init__(self):
            self.logger = FakeLogger()

    act = ga_module.GFAActions(env=EnvNoAst())  # type: ignore
    with pytest.raises(RuntimeError):
        act._ensure_astrometry_outputs_ready()


def test_ensure_astrometry_outputs_ready_fallback_uses_existing_astro_files(
    ga_module, monkeypatch
):
    # ensure_astrometry_ready 없고, astro dir에 astro_*.fits가 있으면 바로 반환하는 fallback 커버
    class AstFallback:
        final_astrometry_dir = "/tmp/astrodir"
        dir_path = "/tmp/rawdir"

        def preproc(self):
            raise AssertionError("preproc should not be called when astro exists")

    env = FakeEnv(astrometry=AstFallback())
    act = ga_module.GFAActions(env=env)

    def fake_glob(pattern):
        if pattern.endswith(os.path.join("astrodir", "astro_*.fits")):
            return ["/tmp/astrodir/astro_a.fits", "/tmp/astrodir/astro_b.fits"]
        return []

    monkeypatch.setattr("kspec_gfa_controller.gfa_actions.glob.glob", fake_glob)
    outs = act._ensure_astrometry_outputs_ready()
    assert len(outs) == 2
    assert outs[0].endswith(".fits")


@pytest.mark.parametrize("outcome", ["success", "failed", "missing", "unsupported"])
def test_preproc_fallback(actions, tmp_path, outcome):
    class Solver:
        final_astrometry_dir = str(tmp_path)

    solver = Solver()
    actions.env.astrometry = solver
    output = tmp_path / "astro_x.fits"

    def preproc():
        if outcome == "success":
            output.touch()
        return outcome != "failed"

    if outcome != "unsupported":
        solver.preproc = preproc
    if outcome == "success":
        assert actions._ensure_astrometry_outputs_ready() == [str(output)]
    else:
        errors = {
            "failed": "preproc failed",
            "missing": "outputs not found",
            "unsupported": "has no preproc",
        }
        with pytest.raises(RuntimeError, match=errors[outcome]):
            actions._ensure_astrometry_outputs_ready()


def test_unreadable_raw(actions, tmp_path):
    result = actions._evaluate_pointing_image_quality(tmp_path / "missing.fits")
    assert not result["passed"]
    assert "FileNotFoundError" in result["reasons"][0]
