from __future__ import annotations


def test_imports() -> None:
    from physicalai_studio_plugin import (
        BuildCameraCallable,
        BuildRobotCallable,
        CameraCatalogDefinition,
        CameraCatalogRegistry,
        CameraFieldUiOptions,
        CameraPayloadUiOptions,
        CameraUiFieldItem,
        CameraUiInfoItem,
        CameraUiItem,
        CameraUiSectionOptions,
        CatalogCamera,
        CatalogRegistry,
        CatalogRobot,
        CatalogRobotFactory,
        PayloadContainer,
        PortScanner,
        RobotAdapterOptions,
        RobotAsset,
        RobotCatalogDefinition,
        RobotProbe,
        RobotUiCalibrationItem,
        RobotZeroCalibration,
        SerialPortInfo,
        SimulationArgvBuilder,
        SimulationLaunch,
        SimulationPayloadArgvBuilder,
        SimulationScene,
        camera_field_ui,
        camera_payload_ui,
        shared_robot_name,
        validate_camera_payload_ui,
    )

    exports = (
        BuildCameraCallable,
        BuildRobotCallable,
        CameraCatalogDefinition,
        CameraCatalogRegistry,
        CameraFieldUiOptions,
        CameraPayloadUiOptions,
        CameraUiFieldItem,
        CameraUiInfoItem,
        CameraUiItem,
        CameraUiSectionOptions,
        CatalogCamera,
        CatalogRegistry,
        CatalogRobot,
        CatalogRobotFactory,
        PayloadContainer,
        PortScanner,
        RobotAdapterOptions,
        RobotAsset,
        RobotCatalogDefinition,
        RobotProbe,
        RobotUiCalibrationItem,
        RobotZeroCalibration,
        SerialPortInfo,
        SimulationArgvBuilder,
        SimulationLaunch,
        SimulationPayloadArgvBuilder,
        SimulationScene,
        camera_field_ui,
        camera_payload_ui,
        shared_robot_name,
        validate_camera_payload_ui,
    )
    assert len(exports) == 31


def test_camera_contract_has_no_unused_capability_flags() -> None:
    import dataclasses

    import physicalai_studio_plugin as sdk

    assert not hasattr(sdk, "CameraCapabilities")
    assert "capabilities" not in {field.name for field in dataclasses.fields(sdk.CameraCatalogDefinition)}
