from setuptools import setup

name = "numbat_approach_planner"
setup(name=name, version="0.1.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]),
                  (f"share/{name}", ["package.xml"])],
      install_requires=["setuptools"], zip_safe=True,
      maintainer="Numbat team", maintainer_email="numbat-team@users.noreply.github.com",
      description="Approach-pose selection (NAV-11)", license="MIT", tests_require=["pytest"],
      entry_points={"console_scripts": ["approach_planner = numbat_approach_planner.node:main"]})
