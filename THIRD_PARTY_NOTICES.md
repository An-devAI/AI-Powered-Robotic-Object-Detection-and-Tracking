# Third-party notices

## Referenced and adapted ROS detection conversion

The geometry/hypothesis conversion in
`ros2_ws/src/robotic_vision_ros/robotic_vision_ros/messages.py` is adapted from
the supplied `yolo26_ros2-main` source. The new package never imports that source
directory. Its supplied LICENSE contains the following notice:

```text
MIT License

Copyright (c) 2026 mikelikesrobots

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## External dependencies

Ultralytics and its official weights are external dependencies, not covered
by this project's MIT license. Their licensing information is available at
https://docs.ultralytics.com/models/yolo26 and in the installed package.
PyTorch, torchvision, OpenCV, NumPy, PyYAML and ROS packages retain their own
licenses. No third-party model weights are bundled with this project.
