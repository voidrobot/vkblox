# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

import glob
import os

from setuptools import find_packages, setup

package_name = "ventuno_q_segmentation"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob.glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="void (voidrobot)",
    maintainer_email="jjieureka@gmail.com",
    description=(
        "Arduino VENTUNO Q Hexagon NPU 2D segmentation ROS 2 node "
        "publishing mono8 masks for vkblox."
    ),
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "segmentation_node = ventuno_q_segmentation.segmentation_node:main",
        ],
    },
)
