from setuptools import setup

name = "numbat_arm_driver"
setup(name=name, version="0.1.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]),
                  (f"share/{name}", ["package.xml"])],
      install_requires=["setuptools"], zip_safe=True,
      maintainer="Numbat team", maintainer_email="numbat-team@users.noreply.github.com",
      description="Mock-first myCobot arm driver with guarded execution and record/replay",
      license="MIT", tests_require=["pytest"],
      entry_points={"console_scripts": ["arm_driver = numbat_arm_driver.node:main",
                                        "arm_record_replay = numbat_arm_driver.tools:main"]})
