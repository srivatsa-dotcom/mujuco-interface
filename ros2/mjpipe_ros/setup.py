from glob import glob

from setuptools import setup

setup(
    name="mjpipe_ros",
    version="0.1.0",
    packages=["mjpipe_ros"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/mjpipe_ros"]),
        ("share/mjpipe_ros", ["package.xml"]),
        ("share/mjpipe_ros/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    license="Apache-2.0",
    entry_points={"console_scripts": [
        "policy_node = mjpipe_ros.policy_node:main",
        "record = mjpipe_ros.record:main",
    ]},
)
