from glob import glob

from setuptools import setup

name = "treadmap_robot"
setup(
    name=name,
    version="0.1.0",
    packages=[name, name + ".nets"],
    package_data={name: ["*.cpp", "data/*.npz"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + name]),
        ("share/" + name, ["package.xml"]),
        ("share/" + name + "/config", glob("config/*.yaml")),
        ("share/" + name + "/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="field team",
    maintainer_email="none@example.com",
    description="Field drives of a small tracked robot",
    license="BSD-3-Clause",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "guard = treadmap_robot.guard_node:main",
            "button = treadmap_robot.button_node:main",
            "load = treadmap_robot.load_node:main",
            "planner = treadmap_robot.planner_node:main",
            "eye = treadmap_robot.eye_node:main",
            "drives = treadmap_robot.manager:main",
            "report = treadmap_robot.report:main",
            "check = treadmap_robot.check:main",
            "teach = treadmap_robot.teach:main",
            "test_drive = treadmap_robot.testdrive:main",
            "simrobot = treadmap_robot.simrobot:main",
        ],
    },
)
