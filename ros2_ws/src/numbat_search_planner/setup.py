from setuptools import setup

name = "numbat_search_planner"
setup(name=name, version="0.1.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]),
                  (f"share/{name}", ["package.xml"])],
      install_requires=["setuptools"], zip_safe=True,
      maintainer="Numbat team", maintainer_email="numbat-team@users.noreply.github.com",
      description="Coverage search planner (NAV-05)", license="MIT", tests_require=["pytest"],
      entry_points={"console_scripts": ["search_planner = numbat_search_planner.node:main"]})
