#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>

using namespace cv;
using namespace std;

/*
===========================================================
FUNCION HSV → BGR

C = V * S
X = C * (1 - |((H/60) mod 2) - 1|)
m = V - C
===========================================================
*/
Vec3b hsv2bgr(double H, double S, double V) {

    H = H * 2; // OpenCV H [0,180] → [0,360]

    S = S / 255.0;
    V = V / 255.0;

    double C = V * S;
    double X = C * (1 - fabs(fmod(H / 60.0, 2) - 1));
    double m = V - C;

    double r = 0, g = 0, b = 0;

    if (0 <= H && H < 60) { r = C; g = X; b = 0; }
    else if (60 <= H && H < 120) { r = X; g = C; b = 0; }
    else if (120 <= H && H < 180) { r = 0; g = C; b = X; }
    else if (180 <= H && H < 240) { r = 0; g = X; b = C; }
    else if (240 <= H && H < 300) { r = X; g = 0; b = C; }
    else { r = C; g = 0; b = X; }

    return Vec3b((b + m) * 255, (g + m) * 255, (r + m) * 255);
}


int main() {

    /*
    ===========================================================
    CARGA DE IMAGEN PNG
    ===========================================================
    */
    Mat img = imread("descarga.png", IMREAD_UNCHANGED);

    if (img.empty()) {
        cout << "Error cargando descarga.png" << endl;
        return -1;
    }

    // Si PNG tiene canal alfa, eliminarlo MANUALMENTE
    if (img.channels() == 4) {
        Mat img_bgr(img.rows, img.cols, CV_8UC3);
        for (int y = 0; y < img.rows; y++) {
            for (int x = 0; x < img.cols; x++) {
                Vec4b p = img.at<Vec4b>(y, x);
                img_bgr.at<Vec3b>(y, x) = Vec3b(p[0], p[1], p[2]);
            }
        }
        img = img_bgr;
        cout << "Canal alfa eliminado manualmente." << endl;
    }

    int rows = img.rows;
    int cols = img.cols;
    int N = rows * cols;

    /*
    ===========================================================
    EJERCICIO 1 - RGB → HSV MANUAL
    ===========================================================
    */
    Mat img_hsv(rows, cols, CV_8UC3);

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {

            Vec3b p = img.at<Vec3b>(y, x);

            double B = p[0] / 255.0;
            double G = p[1] / 255.0;
            double R = p[2] / 255.0;

            double Cmax = max(R, max(G, B));
            double Cmin = min(R, min(G, B));
            double delta = Cmax - Cmin;

            double H = 0;
            if (delta == 0) H = 0;
            else if (Cmax == R) H = 60 * fmod((G - B) / delta, 6);
            else if (Cmax == G) H = 60 * ((B - R) / delta + 2);
            else H = 60 * ((R - G) / delta + 4);

            if (H < 0) H += 360;
            H /= 2; // OpenCV format

            double S = (Cmax == 0) ? 0 : (delta / Cmax) * 255;
            double V = Cmax * 255;

            img_hsv.at<Vec3b>(y, x) = Vec3b(H, S, V);
        }
    }

    imwrite("1_hsv_manual.bmp", img_hsv);

    /*
    ===========================================================
    EJERCICIO 2 - AUMENTAR SATURACIÓN
    ===========================================================
    */
    Mat img_hsv_sat = img_hsv.clone();

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {

            Vec3b& p = img_hsv_sat.at<Vec3b>(y, x);
            double S = p[1] * 1.5;
            if (S > 255) S = 255;
            p[1] = S;
        }
    }

    imwrite("2_hsv_sat.bmp", img_hsv_sat);

    /*
    ===========================================================
    HSV → BGR MANUAL
    ===========================================================
    */
    Mat img_sat_bgr(rows, cols, CV_8UC3);

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            Vec3b p = img_hsv_sat.at<Vec3b>(y, x);
            img_sat_bgr.at<Vec3b>(y, x) = hsv2bgr(p[0], p[1], p[2]);
        }
    }

    imwrite("3_sat_bgr.bmp", img_sat_bgr);

    /*
    ===========================================================
    EJERCICIO 4 - GRAY WORLD
    ===========================================================
    */
    double sumR = 0, sumG = 0, sumB = 0;

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            Vec3b p = img.at<Vec3b>(y, x);
            sumB += p[0];
            sumG += p[1];
            sumR += p[2];
        }
    }

    double avgR = sumR / N;
    double avgG = sumG / N;
    double avgB = sumB / N;
    double gray_avg = (avgR + avgG + avgB) / 3.0;

    double sR = gray_avg / avgR;
    double sG = gray_avg / avgG;
    double sB = gray_avg / avgB;

    Mat img_grayworld = img.clone();
    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            Vec3b& p = img_grayworld.at<Vec3b>(y, x);
            p[2] = min(p[2] * sR, 255.0);
            p[1] = min(p[1] * sG, 255.0);
            p[0] = min(p[0] * sB, 255.0);
        }
    }

    imwrite("4_grayworld.bmp", img_grayworld);

    /*
    ===========================================================
    EJERCICIO 6 - GAMMA
    ===========================================================
    */
    double gamma = 1.5;
    uchar LUT[256];

    for (int i = 0; i < 256; i++) {
        LUT[i] = pow(i / 255.0, gamma) * 255;
    }

    Mat img_gamma = img.clone();
    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            Vec3b& p = img_gamma.at<Vec3b>(y, x);
            p[0] = LUT[p[0]];
            p[1] = LUT[p[1]];
            p[2] = LUT[p[2]];
        }
    }

    imwrite("5_gamma.bmp", img_gamma);

    /*
    ===========================================================
    EJERCICIO 7 - VIÑETEO
    ===========================================================
    */
    double k = 0.4;
    int cx = cols / 2;
    int cy = rows / 2;
    double dmax = sqrt(cx * cx + cy * cy);

    Mat img_vignette = img.clone();

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {

            double d = sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
            double dn = d / dmax;
            double f = 1.0 / (1 - k * dn * dn);

            Vec3b& p = img_vignette.at<Vec3b>(y, x);
            p[0] = min(p[0] * f, 255.0);
            p[1] = min(p[1] * f, 255.0);
            p[2] = min(p[2] * f, 255.0);
        }
    }

    imwrite("6_vignette.bmp", img_vignette);

    cout << "Procesamiento completo. Todas las imágenes guardadas." << endl;
    return 0;
}