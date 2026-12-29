#!/bin/bash
sudo apt update
sudo apt install -y default-jdk python3-pip
export JAVA_HOME=$(dirname $(dirname $(readlink -f $(which java))))
pip3 install pyspark numpy matplotlib