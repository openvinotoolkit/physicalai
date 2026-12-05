from __future__ import annotations

from pathlib import Path


class _FakeRegistry:
    def __init__(self) -> None:
        self.definitions: list[object] = []

    def register_robot(self, definition: object) -> None:
        self.definitions.append(definition)


def test_package_exports_adapter_symbols() -> None:
    from physicalai_ros2_plugin import RosCamera, RosRobot, RosRobotObservation

    assert RosRobot.__name__ == "RosRobot"
    assert RosRobotObservation.__name__ == "RosRobotObservation"
    assert RosCamera.__name__ == "RosCamera"


def test_register_physicalai_studio_plugin() -> None:
    from physicalai_ros2_plugin.studio_catalog import register_physicalai_studio_plugin

    registry = _FakeRegistry()
    register_physicalai_studio_plugin(registry)

    assert {definition.type for definition in registry.definitions} == {"ROS2_Leader", "ROS2_Follower"}


def test_get_urdf_path_points_at_bundled_directory() -> None:
    from physicalai_ros2_plugin import get_urdf_path

    path = get_urdf_path()
    assert isinstance(path, Path)
    assert (path / "README.md").exists()
