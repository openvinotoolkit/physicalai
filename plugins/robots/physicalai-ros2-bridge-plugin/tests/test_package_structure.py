from __future__ import annotations


class _FakeRegistry:
    def __init__(self) -> None:
        self.definitions: list[object] = []
        self.camera_definitions: list[object] = []

    def register_robot(self, definition: object) -> None:
        self.definitions.append(definition)

    def register_camera(self, definition: object) -> None:
        self.camera_definitions.append(definition)


def test_package_exports_adapter_symbols() -> None:
    from physicalai_ros2_bridge_plugin import RosCamera, RosRobot, RosRobotObservation

    assert RosRobot.__name__ == "RosRobot"
    assert RosRobotObservation.__name__ == "RosRobotObservation"
    assert RosCamera.__name__ == "RosCamera"


def test_register_physicalai_studio_plugin() -> None:
    from physicalai_ros2_bridge_plugin.studio_catalog import register_physicalai_studio_plugin

    registry = _FakeRegistry()
    register_physicalai_studio_plugin(registry)

    assert {definition.type for definition in registry.definitions} == {"ROS2_Leader", "ROS2_Follower"}
    assert {definition.type for definition in registry.camera_definitions} == {"ROS2_Camera"}
