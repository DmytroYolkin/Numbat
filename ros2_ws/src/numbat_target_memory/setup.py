from glob import glob

from setuptools import setup

name = "numbat_target_memory"
setup(name=name, version="0.1.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]),
                  (f"share/{name}", ["package.xml"]),
                  (f"share/{name}/launch", glob("launch/*.launch.py")),
                  (f"share/{name}/rviz", glob("rviz/*.rviz"))],
      install_requires=["setuptools"], zip_safe=True,
      maintainer="Numbat team", maintainer_email="numbat-team@users.noreply.github.com",
      description="Target memory (NAV-06)", license="MIT", tests_require=["pytest"],
      entry_points={"console_scripts": ["target_memory = numbat_target_memory.node:main",
                                        "target_markers = numbat_target_memory.markers:main"]})
