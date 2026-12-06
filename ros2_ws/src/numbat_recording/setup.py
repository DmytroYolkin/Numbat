from setuptools import setup

name = "numbat_recording"
setup(name=name, version="0.1.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]),
                  (f"share/{name}", ["package.xml"])],
      install_requires=["setuptools"], zip_safe=True,
      maintainer="Numbat team", maintainer_email="numbat-team@users.noreply.github.com",
      description="Gamepad episode staging for offline VLA dataset export", license="MIT",
      tests_require=["pytest"],
      entry_points={"console_scripts": ["recording_arm = numbat_recording.node:main"]})
