from glob import glob

from setuptools import setup

name = "numbat_bringup"
setup(name=name, version="0.1.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]),
                  (f"share/{name}", ["package.xml"]),
                  (f"share/{name}/launch", glob("launch/*.launch.py"))],
      install_requires=["setuptools"], zip_safe=True,
      maintainer="Numbat team", maintainer_email="numbat-team@users.noreply.github.com",
      description="Per-layer launch files and full-stack bringup (DEL-01)", license="MIT", tests_require=["pytest"])
