from setuptools import setup

package_name = "numbat_capture"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Numbat team",
    maintainer_email="numbat-team@users.noreply.github.com",
    description="Rate-limited colour + depth + camera_info pair capture for dataset recording (#111)",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "frame_capture = numbat_capture.node:main",
        ],
    },
)
