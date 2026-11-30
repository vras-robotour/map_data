"""
Static checks for launch/osm_cloud.launch.py.

The ROS launch packages are not installed outside a ROS workspace and a whole
launch-description graph is impractical to mock, so the file's AST is parsed
instead: every ``DeclareLaunchArgument`` must be consumed via
``LaunchConfiguration`` (or ``map_data.utils.launch.given``) and vice versa, so a
new or renamed argument cannot silently become a no-op.

Where `launch`/`launch_ros`/`ament_index_python` are importable, a smoke test
also builds the LaunchDescription.
"""

import ast
from pathlib import Path

import pytest

_LAUNCH_FILE = Path(__file__).resolve().parents[1] / "launch" / "osm_cloud.launch.py"


def _parse_launch_file() -> ast.Module:
    source = _LAUNCH_FILE.read_text()
    return ast.parse(source, filename=str(_LAUNCH_FILE))


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _string_literal(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _declared_and_used_args(tree: ast.Module) -> tuple[set[str], set[str]]:
    """
    Collect launch-argument names declared via DeclareLaunchArgument("name", ...)
    and names referenced via LaunchConfiguration("name") or given(context, "name", ...)
    anywhere in the module.
    """
    declared: set[str] = set()
    used: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name == "DeclareLaunchArgument" and node.args:
            arg_name = _string_literal(node.args[0])
            if arg_name is not None:
                declared.add(arg_name)
        elif name == "LaunchConfiguration" and node.args:
            arg_name = _string_literal(node.args[0])
            if arg_name is not None:
                used.add(arg_name)
        elif name == "given" and len(node.args) > 1:
            arg_name = _string_literal(node.args[1])
            if arg_name is not None:
                used.add(arg_name)
    return declared, used


def test_launch_file_exists():
    assert _LAUNCH_FILE.is_file()


def test_every_declared_launch_argument_is_referenced():
    """
    Every DeclareLaunchArgument is consumed via LaunchConfiguration (or given)
    somewhere in the file; an unused one silently does nothing when set.
    """
    tree = _parse_launch_file()
    declared, used = _declared_and_used_args(tree)

    assert declared, "expected at least one DeclareLaunchArgument in the launch file"

    dead_args = declared - used
    assert not dead_args, (
        "launch argument(s) declared but never referenced via LaunchConfiguration "
        f"(dead arguments): {sorted(dead_args)}"
    )


def test_no_launch_configuration_references_undeclared_argument():
    """
    Every LaunchConfiguration("name") / given(context, "name") must correspond
    to a declared argument — catches typos/renames that would raise at launch time.
    """
    tree = _parse_launch_file()
    declared, used = _declared_and_used_args(tree)

    undeclared = used - declared
    assert not undeclared, (
        f"LaunchConfiguration references argument(s) never declared: {sorted(undeclared)}"
    )


def test_default_config_files_exist():
    """A ``default_value="<name>.yaml"`` must name a file in config/, or launching fails."""
    config_dir = _LAUNCH_FILE.parents[1] / "config"
    defaults = []
    for node in ast.walk(_parse_launch_file()):
        if isinstance(node, ast.Call) and _call_name(node) == "DeclareLaunchArgument":
            for keyword in node.keywords:
                value = _string_literal(keyword.value) if keyword.arg == "default_value" else None
                if value and value.endswith(".yaml"):
                    defaults.append(value)

    assert defaults, "expected yaml defaults (osm_grid_params)"
    missing = [name for name in defaults if not (config_dir / name).is_file()]
    assert not missing, f"launch argument defaults name missing config files: {missing}"


def test_map_files_are_forwarded_only_when_given():
    """An empty launch argument must not override a ``mapdata_file`` set in the yaml."""
    tree = _parse_launch_file()
    given_args = {
        _string_literal(node.args[1])
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _call_name(node) == "given" and len(node.args) > 1
    }
    dict_keys = {
        _string_literal(key)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key in node.keys
        if key is not None
    }

    assert {"mapdata_file", "gpx_file"} <= given_args
    assert not {"mapdata_file", "gpx_file"} & dict_keys


def test_map_files_resolve_with_the_package_resolver():
    """utils.config.resolve_data_file expands ``~`` and falls back to demo/, as route_planner."""
    tree = _parse_launch_file()
    functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "map_data.utils.config"
        for alias in node.names
    }

    assert "_resolve_data_file" not in functions
    assert "resolve_data_file" in imported


def test_use_sim_time_is_declared_and_forwarded():
    """As route_planner.launch.py does: a bag or simulator needs both nodes on sim time."""
    tree = _parse_launch_file()
    declared, _ = _declared_and_used_args(tree)
    dict_keys = {
        _string_literal(key)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key in node.keys
        if key is not None
    }

    assert "use_sim_time" in declared
    assert "use_sim_time" in dict_keys


def test_generate_launch_description_is_defined():
    tree = _parse_launch_file()
    top_level_funcs = {
        node.name for node in ast.iter_child_nodes(tree) if isinstance(node, ast.FunctionDef)
    }
    assert "generate_launch_description" in top_level_funcs


# ── optional: real smoke test when ROS2 launch packages are available ──────


def test_generate_launch_description_smoke():
    """
    Importing the launch file builds a LaunchDescription. Skipped outside a ROS2
    workspace.
    """
    launch = pytest.importorskip("launch")
    pytest.importorskip("launch_ros")
    pytest.importorskip("ament_index_python")

    import importlib.util

    spec = importlib.util.spec_from_file_location("osm_cloud_launch_module", _LAUNCH_FILE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    description = module.generate_launch_description()
    assert isinstance(description, launch.LaunchDescription)
