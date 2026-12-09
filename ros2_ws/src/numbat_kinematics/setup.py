from setuptools import setup

name = "numbat_kinematics"
setup(name=name, version="0.1.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]),
                  (f"share/{name}", ["package.xml"])],
      install_requires=["setuptools"], zip_safe=True,
      maintainer="Numbat team", maintainer_email="numbat-team@users.noreply.github.com",
      description="myCobot 280 M5 forward kinematics, fk_provider for the arm driver, gate G1 tool, top-down grasp IK",
      license="MIT", tests_require=["pytest"],
      entry_points={"console_scripts": ["numbat_g1_check = numbat_kinematics.g1_check:main",
                                      "numbat_ik_check = numbat_kinematics.ik_check:main",
                                      "numbat_feasibility = numbat_kinematics.feasibility:main"]})
