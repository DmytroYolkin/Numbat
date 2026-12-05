from setuptools import setup

name = "numbat_coordinator"
setup(name=name, version="0.1.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]),
                  (f"share/{name}", ["package.xml"])],
      install_requires=["setuptools"], zip_safe=True,
      maintainer="Numbat team", maintainer_email="numbat-team@users.noreply.github.com",
      description="Task coordinator state machine (#67)", license="MIT", tests_require=["pytest"],
      entry_points={"console_scripts": ["coordinator = numbat_coordinator.node:main"]})
