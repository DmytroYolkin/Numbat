from glob import glob

from setuptools import setup

package_name = "numbat_mock"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config/scenarios", glob("config/scenarios/*.yaml")),
        (f"share/{package_name}/config/worlds", glob("config/worlds/*.yaml") + glob("config/worlds/*.pgm")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Numbat team",
    maintainer_email="numbat-team@users.noreply.github.com",
    description="Mock robot nodes, camera/bag replay and fake tegrastats (#6)",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "mock_base = numbat_mock.base:main",
            "mock_scan = numbat_mock.scan:main",
            "mock_arm = numbat_mock.arm:main",
            "camera_replay = numbat_mock.camera_replay:main",
            "mock_control_link = numbat_mock.control_link:main",
            "fake_tegrastats = numbat_mock.fake_tegrastats:main",
        ],
    },
)
