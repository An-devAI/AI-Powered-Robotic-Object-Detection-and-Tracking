from glob import glob

from setuptools import find_packages, setup

package_name = "robotic_vision_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "LICENSE"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools", "robotic-vision==0.1.0"],
    zip_safe=False,
    maintainer="Project contributors",
    maintainer_email="maintainer@example.invalid",
    description="ROS 2 adapter for robotic-vision; install the core with its inference extra first",
    license="MIT",
    entry_points={"console_scripts": ["vision_node = robotic_vision_ros.node:main"]},
)
