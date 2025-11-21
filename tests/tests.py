from test_utils import post

PORT = 5000


def test_all_tasks():
    test_data = [
        {"model": "yolo11x.pt", "port": PORT},
        {"model": "yolo11x-seg.pt", "port": PORT},
        {"model": "yolo11x-cls.pt", "port": PORT},
        {"model": "yolo11x-pose.pt", "port": PORT},
        {"model": "yolo11x-obb.pt", "port": PORT},
    ]
    for td in test_data:
        response = post(**td)
        assert (response.status_code == 200)


test_all_tasks()
