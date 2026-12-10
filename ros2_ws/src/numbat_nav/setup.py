from glob import glob
import os
from setuptools import setup

name = "numbat_nav"
setup(
    name=name,
    version="0.1.0",
    packages=[name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{name}"]),
        (f"share/{name}", ["package.xml", "README.md"]),
        (os.path.join("share", name, "launch"), glob("launch/*.py")),
        (os.path.join("share", name, "config"), glob("config/*.yaml")),
        (os.path.join("share", name, "config", "controllers"), glob("config/controllers/*.yaml")),
        (os.path.join("share", name, "maps"), glob("maps/*")),
    ],
    install_requires=["setuptools"],
    entry_points={
        "console_scripts": [
            "arena_from_map = numbat_nav.arena_map:main",
            "mark_station = numbat_nav.stations:main",
            "save_map = numbat_nav.map_tools:main",
            "scan_relay = numbat_nav.scan_relay:main",
        ],
    },
    zip_safe=True,
    maintainer="Numbat team",
    maintainer_email="numbat-team@users.noreply.github.com",
    description="Nav2 and AMCL configuration and launch for Numbat",
    license="MIT",
    tests_require=["pytest"],
)
