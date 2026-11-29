"""Prueba de humo: el paquete y sus dependencias base se importan correctamente."""

import cv2
import numpy as np

import pulpeo
from pulpeo.cli.main import main


def test_version():
    assert pulpeo.__version__ == "0.6.0"


def test_opencv_has_ffmpeg():
    # La lectura de archivos, RTSP y MJPEG depende del backend FFmpeg de OpenCV.
    assert "FFMPEG:                      YES" in cv2.getBuildInformation()


def test_cli_runs():
    assert main([]) == 0


def test_numpy_image_roundtrip():
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    assert cv2.imdecode(buf, cv2.IMREAD_COLOR).shape == img.shape
