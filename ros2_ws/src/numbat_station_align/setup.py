from glob import glob
from setuptools import setup

name = "numbat_station_align"
setup(
    name=name,
    version="0.1.0",
    packages=[name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{name}"]),
        (f"share/{name}", ["package.xml", "README.md"]),
        (f"share/{name}/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Numbat team",
    maintainer_email="numbat-team@users.noreply.github.com",
    description="AprilTag station docking controller on /cmd_vel_smoothed (NAV-12)",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "station_align = numbat_station_align.node:main",
        ],
    },
)
