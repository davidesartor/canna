"""The run config: dataclass defaults, then LISA_CONFIG=<size>, then LISA_<FIELD> env vars."""

import dataclasses
import datetime
import os
import random
import sys
from pathlib import Path

import yaml

# the heads and blocks of the network, 64 wide per head, by the config's name
SIZES = dict(XS=4, S=6, B=8, L=12, XL=16)
CHOICES = dict(
    weights=("last", "best"),
    bf16=("none", "backbone"),
)
# what a finished run's config.yaml lets an eval change; a resume, also the length
EVAL_FIELDS = ("ode_steps", "n_validation", "weights", "bf16")
RESUME_FIELDS = ("total_steps", "snapshot_every", "ode_steps", "n_validation", "weights")
LOCATION_FIELDS = ("output_dir", "run")
ADJECTIVES = """
agile airy amber ancient arctic azure balmy bold brave breezy bright brisk calm cheery clever cosmic
cozy crimson crisp curly dapper deft dreamy dusty eager faint fancy fierce fleet fluffy frosty fuzzy
gentle glossy golden grand hardy hazy hidden hollow humble icy jade jolly jovial keen kind lively
lofty loyal lucid lucky lunar mellow merry mighty misty mossy nimble noble odd opal pale plucky
polar proud quaint quiet radiant rapid regal rosy royal ruby rusty sandy serene shiny silent sleepy
sly snowy solar spry steady stormy sunny swift tawny tender tidy tiny velvet vivid warm wary wild
witty young zesty
""".split()
NOUNS = """
acorn aurora badger bamboo basin beacon bison boulder breeze brook cactus canyon cedar cliff cloud
comet condor coral cove crane delta dolphin dune eagle eclipse ember falcon fern ferret finch fjord
forest galaxy gecko geyser glacier grove gull harbor hawk heath heron ibis iris island jaguar
kestrel kiwi koala lagoon lantern lark lotus lynx maple marsh meadow mesa meteor moose moth nebula
nova oasis ocelot orbit osprey otter panda pebble pine plume prairie puffin pulsar quartz quasar
rapids raven reef river sparrow spruce summit swan thistle thunder tide tiger topaz tulip tundra
valley vortex walrus willow wolf wren yak zephyr
""".split()


@dataclasses.dataclass(frozen=True)
class Config:
    """Everything a run reads: the problem and network kwargs and the training/eval settings."""

    name: str = "B"
    # the loudest sources inferred in a window, by subband
    n_sources: dict = dataclasses.field(
        default_factory=lambda: {1: 4, 2: 32, 3: 64, 4: 32, 5: 4}
    )
    # LisaGB's other fields, shared by the subbands; window_f0 decides how often each is drawn
    problem: dict = dataclasses.field(default_factory=dict)
    network: dict = dataclasses.field(default_factory=dict)
    output_dir: Path = Path("outputs")
    # the run's directory name under output_dir/runs, and the commit it trained at
    run: str = ""
    commit: str = ""
    seed: int = 0
    # optimizer: Muon's lr and decoupled decay (per unit lr) and AdamW's lr, all at XS's width (optim.py scales
    # them to the network's), the warmup and the 1 - sqrt cooldown
    batch_size: int = 1024
    learning_rate: float = 2e-4
    adam_learning_rate: float = 2e-4
    weight_decay: float = 0.1
    warmup_steps: int = 5_000
    cooldown_frac: float = 0.2
    # batch_size counts the (z0, t) draws, `draws` of them per observation
    draws: int = 16
    total_steps: int = 240_000
    # steps per epoch
    log_interval: int = 600
    # steps between the weight average's losses, on a fresh training batch and the eval catalog of each subband
    eval_interval: int = 120
    # the eval's sampler steps, and its validation's prior injections per subband
    ode_steps: int = 32
    n_validation: int = 1000
    # the latest checkpoint, or the one with the lowest catalog frame + flow
    weights: str = "last"
    # what runs in bfloat16: nothing, or the whole backbone
    bf16: str = "backbone"
    # epochs between kept snapshots, 0 for none: 24k steps
    snapshot_every: int = 40
    # <run>/<epoch>: a new run, on the current commit, that starts from <run>'s snapshot at <epoch>
    # (train.continue_config); LISA_<FIELD> env vars may change any field, e.g. total_steps to cool down from there
    continue_from: str = ""

    def __post_init__(self):
        for field, choices in CHOICES.items():
            assert getattr(self, field) in choices, f"{field} must be one of {choices}"
        assert set(self.n_sources) == {1, 2, 3, 4, 5}, f"n_sources {self.n_sources} is not one number per subband"
        assert all(
            isinstance(n, int) and n > 0 for n in self.n_sources.values()
        ), f"n_sources {self.n_sources} must be positive integers"
        assert (
            self.log_interval % self.eval_interval == 0
        ), "eval_interval must divide log_interval"
        assert self.batch_size % self.draws == 0, "draws must divide batch_size"

    @property
    def run_dir(self) -> Path:
        assert self.run, "no run: set LISA_RUN=<name>"
        return self.output_dir / "runs" / self.run


def coerce(default, value):
    """A yaml/env/kwarg value as the type of the field's default."""
    if isinstance(default, bool):
        assert isinstance(value, bool), f"{value!r} is not a bool"
        return value
    if isinstance(default, dict):
        assert isinstance(value, dict), f"{value!r} is not a mapping"
        return value
    # yaml reads 1e6 as a string
    if isinstance(default, int) and not isinstance(value, int):
        number = float(value)
        assert number.is_integer(), f"{value!r} is not an integer"
        return int(number)
    return type(default)(value)


def env_layer() -> dict:
    """The LISA_<FIELD> env vars, yaml-parsed, by field name; an empty one counts as unset."""
    return {
        var.removeprefix("LISA_").lower(): yaml.safe_load(text)
        for var, text in os.environ.items()
        if var.startswith("LISA_")
        and var != "LISA_CONFIG"
        and text.strip()
    }


def merge(layers: list[dict], values: dict | None = None) -> dict:
    """Fold config layers into one field -> value dict, each value coerced to its field's type; dicts merge over the defaults."""
    defaults = Config()
    fields = {f.name for f in dataclasses.fields(Config)} - {"name"}
    values = dict(values or {})
    for layer in layers:
        unknown = set(layer) - fields
        assert not unknown, f"unknown config fields {sorted(unknown)}"
        for field, value in layer.items():
            value = coerce(getattr(defaults, field), value)
            if isinstance(value, dict):
                value = {**values.get(field, getattr(defaults, field)), **value}
            values[field] = value
    return values


def load(name: str | None = None, **overrides) -> Config:
    """Take the network of SIZES[<name>] over the defaults, then LISA_<FIELD> env vars, then `overrides`; dicts merge."""
    name = name or os.environ.get("LISA_CONFIG", Config.name)
    assert name in SIZES, f"config {name!r} is not one of {list(SIZES)}"
    n = SIZES[name]
    network = dict(hidden_dim=64 * n, num_heads=n, num_blocks=n)
    return Config(name=name, **merge([dict(network=network), env_layer(), overrides]))


def load_run(
    run: str | None = None, allowed: tuple[str, ...] = EVAL_FIELDS, **overrides
) -> Config:
    """A run's config.yaml; env vars and `overrides` may change only `allowed` fields (and where the run lives)."""
    layer = merge([env_layer(), overrides])
    if run:
        layer["run"] = run
    output_dir = layer.get("output_dir", Config.output_dir)
    assert layer.get("run"), "no run: set LISA_RUN=<name>"
    with open(Path(output_dir) / "runs" / layer["run"] / "config.yaml") as file:
        stored = yaml.safe_load(file)
    name = stored.pop("name")
    stored = merge([stored])

    fixed = sorted(
        field
        for field, value in merge([layer], stored).items()
        if field not in allowed + LOCATION_FIELDS and value != stored.get(field)
    )
    assert (
        not fixed
    ), f"{fixed} are fixed by the run's config.yaml; only {allowed} may change"
    location = dict(output_dir=Path(output_dir), run=layer["run"])
    return Config(name=name, **(merge([layer], stored) | location))


def save(config: Config, path: Path) -> None:
    """Write the resolved config as yaml, the run's source of truth."""
    values = dataclasses.asdict(config)
    values["output_dir"] = str(values["output_dir"])
    with open(path, "w") as file:
        yaml.safe_dump(values, file, sort_keys=False)


def run_name(name: str, output_dir: Path | str = Config.output_dir) -> str:
    """A fresh <yymmdd>-<adjective>-<noun>-<config> run name, its dir under output_dir/runs created so no other run takes it."""
    (Path(output_dir) / "runs").mkdir(parents=True, exist_ok=True)
    while True:
        run = f"{datetime.date.today():%y%m%d}-{random.choice(ADJECTIVES)}-{random.choice(NOUNS)}-{name}"
        try:
            (Path(output_dir) / "runs" / run).mkdir()
            return run
        except FileExistsError:
            continue


def eval_dir(config: Config, epoch: int, **stage: object) -> Path:
    """<run>/eval/<epoch>-<weights>-<ode_steps>[-<bf16>]/, its eval.yaml recording the settings and `stage`'s."""
    # the eval's precision is named only when it is not the default backbone one
    tag = f"{epoch}-{config.weights}-{config.ode_steps}"
    if config.bf16 != Config.bf16:
        tag += f"-{config.bf16}"
    path = config.run_dir / "eval" / tag
    path.mkdir(parents=True, exist_ok=True)
    settings = dict(
        epoch=int(epoch),
        weights=config.weights,
        ode_steps=config.ode_steps,
        bf16=config.bf16,
    )
    settings |= stage
    record = path / "eval.yaml"
    if record.exists():
        with open(record) as file:
            stored = yaml.safe_load(file)
        clash = sorted(k for k in settings if k in stored and stored[k] != settings[k])
        assert not clash, f"{path} was evaluated with other {clash}: {stored}"
        settings = stored | settings
    with open(record, "w") as file:
        yaml.safe_dump(settings, file, sort_keys=False)
    return path


def band_dir(out_dir: Path, band: int) -> Path:
    """An eval's folder for one subband."""
    path = out_dir / f"band{band}"
    path.mkdir(exist_ok=True)
    return path


if __name__ == "__main__":
    print(run_name(load(sys.argv[1]).name, load(sys.argv[1]).output_dir))
