from setuptools import setup

name = "numbat_vla_adapter"
setup(name=name, version="0.1.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]),
                  (f"share/{name}", ["package.xml"])],
      install_requires=["setuptools"], zip_safe=True,
      maintainer="Numbat team", maintainer_email="numbat-team@users.noreply.github.com",
      description="VLA ROS adapter (SYS-03, VLA-04)", license="MIT", tests_require=["pytest"],
      entry_points={"console_scripts": ["vla_adapter = numbat_vla_adapter.node:main"]})
