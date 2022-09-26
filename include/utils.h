//
// Created by freelist on 19/07/22.
//

#ifndef ST_HANDEYE_UTILS_H
#define ST_HANDEYE_UTILS_H

#include <iostream>
#include <fstream>
#include <opencv2/opencv.hpp>
#include "Eigen/Core"
#include <Eigen/Geometry>
#include "boost/filesystem.hpp"
#include <boost/algorithm/string/split.hpp>
#include <boost/algorithm/string/classification.hpp>
#include <yaml-cpp/yaml.h>

struct CameraConfig
{
  int id;
  std::string images_filepath;
  std::string poses_filepath;
  std::string detection_filepath;
  std::string cam_calib_filepath;
  std::string init_guess_filepath;
  std::string cam_gt_filepath;
};

struct BoardConfig
{
  int id;
  cv::Size board_size;
  double square_size;
  std::string init_guess_filepath;
};

struct NoiseConfig
{
  int id;
  double noise_tras;
  double noise_rot;
  double noise_pix;
};

struct AppConfig
{
  std::vector<CameraConfig> camera_vector;
  std::vector<BoardConfig> board_vector;
  std::vector<NoiseConfig> noise_vector;
};

float frobeniusNorm(cv::Mat in_mat);

void readAppConfigFile(std::string& cfg_filepath, AppConfig& out_cfg);

double computeReprjError(const std::vector<cv::Point2f>& pts1, const std::vector<cv::Point2f>& pts2);

bool compareFilesWithoutExt(std::string& a, std::string& b);

void retrieveFilesInDir(boost::filesystem::path& input_p, std::vector<std::string >& out, bool sort_output);

void readPoseFromCSV(const std::string& input_path, cv::Mat& out_mat, char delim = ',');

void processSpiritPose(cv::Mat& pose_mat, float scale_t = 1.0, bool invert = false);

std::vector<cv::Point3f> getBoardCornerPositions (cv::Size board_size, float square_size );

void getBoardPose(const cv::Mat& camera_matrix, const cv::Mat& dist_coeffs,
                  cv::Size board_size, float square_size, const std::vector<cv::Point2f>& image_points,
                  std::vector<cv::Point3f>& object_points,
                  cv::Mat &r_vec, cv::Mat &t_vec);

bool findCheckerboardCornersPyr ( cv::Mat img, cv::Size board_size, std::vector<cv::Point2f> &img_pts,
                                  int pyr_num_levels );

void isometry2cvmat(const Eigen::Isometry3d& iso_eig, cv::Mat_<float>* iso_cv);
void cvmat2isometry(const cv::Mat_<float>& iso_cv, Eigen::Isometry3d& iso_eig);

void rottrals2isometrycv(const cv::Mat& rot_cv, 
                         const cv::Mat& t_cv,
                         cv::Mat& iso_cv);

class PinholeCameraModel
{
public:
  PinholeCameraModel(){};
  PinholeCameraModel(const int img_width, const int img_height,
                     const double fx, const double fy,
                     const double cx, const double cy,
                     const double k0, const double k1,
                     const double px, const double py,
                     const double k2, const double k3,
                     const double k4, const double k5)
  {
    img_width_ = img_width; img_height_ = img_height;
    fx_ = fx; fy_ = fy;
    cx_ = cx; cy_ = cy;
    dist_k0_ = k0;
    dist_k1_ = k1;
    dist_px_ = px;
    dist_py_ = py;
    dist_k2_ = k2;
    dist_k3_ = k3;
    dist_k4_ = k4;
    dist_k5_ = k5;
  }

  template < typename _T >
  inline void denormalize( const _T src_pt[2],
                           _T dest_pt[2] ) const
  {
    const _T &x = src_pt[0], &y = src_pt[1];

    _T x2 = x * x, y2 = y * y, xy_dist, r2, r4, r6;
    _T l_radial, h_radial, radial, tangential_x, tangential_y;

    r2 = x2 + y2;
    r6 = r2 * ( r4 = r2 * r2 );

    l_radial = _T(1.0) + _T(dist_k0_) * r2 + _T(dist_k1_) * r4 + _T(dist_k2_) * r6;
    h_radial = _T(1.0)/(_T(1.0) + _T(dist_k3_)*r2 + _T(dist_k4_)*r4 + _T(dist_k5_)*r6);
    radial = l_radial * h_radial;
    xy_dist = _T(2.0) * x * y;
    tangential_x = xy_dist * _T(dist_px_) + _T(dist_py_) * ( r2 + _T(2.0) * x2 );
    tangential_y = xy_dist * _T(dist_py_) + _T(dist_px_) * ( r2 + _T(2.0) * y2 );

    _T x_dist = x * radial + tangential_x;
    _T y_dist = y * radial + tangential_y;

    dest_pt[0] = x_dist * _T(fx_) + _T(cx_);
    dest_pt[1] = y_dist * _T(fy_) + _T(cy_);
  }

  template< typename _T >
  inline void project( const _T scene_pt[3], _T img_pt[2] ) const
  {
    _T norm_img_pt[2] = {scene_pt[0], scene_pt[1]};
    const _T &z = scene_pt[2];
    _T inv_z = _T(1.0)/z;
    norm_img_pt[0] *= inv_z; norm_img_pt[1] *= inv_z;

    denormalize( norm_img_pt, img_pt );
  }

  std::string generateYAMLFilename ( const std::string& filename )
  {
    int pos1 = filename.length() - 4, pos2 = filename.length() - 5;
    std::string ext_str1 = filename.substr ((pos1 > 0)?pos1:0);
    std::string ext_str2 = filename.substr ((pos2 > 0)?pos2:0);

    if( ext_str1.compare(".yml") && ext_str2.compare(".yaml") &&
        ext_str1.compare(".YML") && ext_str2.compare(".YAML") )
      return filename + ".yml";
    else
      return filename;
  }

  void read(const YAML::Node &input)
  {
    img_width_ = input["img_width"].as<int>();
    img_height_ = input["img_height"].as<int>();

    fx_ = input["fx"].as<double>();
    fy_ = input["fy"].as<double>();
    cx_ = input["cx"].as<double>();
    cy_ = input["cy"].as<double>();

    dist_px_ = input["dist_px"].as<double>();
    dist_py_ = input["dist_py"].as<double>();
    dist_k0_ = input["dist_k0"].as<double>();
    dist_k1_ = input["dist_k1"].as<double>();
    dist_k2_ = input["dist_k2"].as<double>();
    dist_k3_ = input["dist_k3"].as<double>();
    dist_k4_ = input["dist_k4"].as<double>();
    dist_k5_ = input["dist_k5"].as<double>();

  }

  bool readFromFile ( const std::string &filename )
  {
    std::string yml_filename = generateYAMLFilename(filename);

    try
    {
      YAML::Node in_node = YAML::LoadFile(yml_filename);
      read(in_node);
    }
    catch(std::exception &e)
    {
      std::cerr << "PinholeCameraModel::readFromFile() failed to load file" << std::endl;
      return false;
    }

    return true;
  }

  // getters
  cv::Mat cameraMatrix() const
  {
    return (cv::Mat_<double>(3,3)  << fx_, 0,   cx_,
        0,   fy_, cy_,
        0,   0,   1);
  };
  cv::Mat distorsionCoeff() const
  {
    return (cv::Mat_<double>(8,1) << dist_k0_, dist_k1_,
        dist_px_, dist_py_,
        dist_k2_, dist_k3_,
        dist_k4_, dist_k5_);
  };
  cv::Size imgSize() const { return cv::Size(img_width_, img_height_); };

  PinholeCameraModel operator=(const PinholeCameraModel& other)
  {
    cv::Size dims = other.imgSize();
    img_width_ = dims.height; img_height_ = dims.height;

    cv::Mat kMat = other.cameraMatrix();
    fx_ = kMat.at<double>(0, 0); fy_ = kMat.at<double>(1, 1);
    cx_ = kMat.at<double>(0, 2); cy_ = kMat.at<double>(1, 2);
   
    cv::Mat d = other.distorsionCoeff();
    dist_k0_ = d.at<double>(0, 0); dist_k1_ = d.at<double>(1, 0); 
    dist_px_ = d.at<double>(2, 0); dist_py_ = d.at<double>(3, 0); 
    dist_k2_ = d.at<double>(4, 0); dist_k3_ = d.at<double>(5, 0);
    dist_k4_ = d.at<double>(6, 0); dist_k5_ = d.at<double>(7, 0);

    return *this;
  }

  virtual ~PinholeCameraModel() = default;

private:
  int img_width_ = 1, img_height_ = 1;
  double fx_ = 1.0, fy_ = 1.0;
  double cx_ = 0.0, cy_ = 0.0;
  double dist_k0_ = 0.0, dist_k1_ = 0.0, dist_px_ = 0.0, dist_py_ = 0.0,
      dist_k2_ = 0.0, dist_k3_ = 0.0, dist_k4_ = 0.0, dist_k5_ = 0.0;
};

namespace tfutils {
  template<typename _T, int _ROWS, int _COLS>
  void openCv2Eigen(const cv::Mat_<_T> &cv_mat,
                    Eigen::Matrix<_T, _ROWS, _COLS> &eigen_mat) {
    //cv_ext_assert(cv_mat.rows == _ROWS && cv_mat.cols == _COLS);
    for (int r = 0; r < _ROWS; r++)
      for (int c = 0; c < _COLS; c++)
        eigen_mat(r, c) = cv_mat(r, c);
  }

  template<typename _T, int _ROWS, int _COLS>
  void eigen2openCv(const Eigen::Matrix<_T, _ROWS, _COLS> &eigen_mat,
                    cv::Mat_<_T> &cv_mat) {
    cv_mat = cv::Mat_<_T>(_ROWS, _COLS);

    for (int r = 0; r < _ROWS; r++)
      for (int c = 0; c < _COLS; c++)
        cv_mat(r, c) = eigen_mat(r, c);
  }

  template<typename _T>
  void rotMat2AngleAxis(const cv::Mat &r_mat, cv::Mat &r_vec) {
    cv::Mat_<_T> tmp_r_mat(r_mat);
    cv::Rodrigues(tmp_r_mat, r_vec);
  }

  template<typename _T>
  void rotMat2AngleAxis(const cv::Mat &r_mat, cv::Vec<_T, 3> &r_vec) {
    cv::Mat_<_T> tmp_r_mat(r_mat), tmp_r_vec;
    cv::Rodrigues(tmp_r_mat, tmp_r_vec);
    r_vec[0] = tmp_r_vec(0);
    r_vec[1] = tmp_r_vec(1);
    r_vec[2] = tmp_r_vec(2);
  }

  template<typename _T>
  void rotMat2AngleAxis(const Eigen::Matrix<_T, 3, 3> &r_mat, cv::Mat &r_vec) {
    cv::Mat_<_T> tmp_r_mat;
    eigen2openCv<_T, 3, 3>(r_mat, tmp_r_mat);
    cv::Rodrigues(tmp_r_mat, r_vec);
  }

  template<typename _T>
  void rotMat2AngleAxis(const Eigen::Matrix<_T, 3, 3> &r_mat, cv::Vec<_T, 3> &r_vec) {
    cv::Mat_<_T> tmp_r_vec;
    rotMat2AngleAxis<_T>(r_mat, tmp_r_vec);
    r_vec[0] = tmp_r_vec(0);
    r_vec[1] = tmp_r_vec(1);
    r_vec[2] = tmp_r_vec(2);
  }

  template<typename _T>
  void angleAxis2RotMat(const cv::Mat &r_vec, cv::Mat &r_mat) {
    cv::Mat_<_T> tmp_r_vec(r_vec);
    cv::Rodrigues(tmp_r_vec, r_mat);
  }

  template<typename _T>
  void angleAxis2RotMat(const cv::Vec<_T, 3> &r_vec, cv::Mat &r_mat) {
    cv::Mat_<_T> tmp_r_vec(r_vec);
    cv::Rodrigues(tmp_r_vec, r_mat);
  }

  template<typename _T>
  void angleAxis2RotMat(const cv::Mat &r_vec, Eigen::Matrix<_T, 3, 3> &r_mat) {
    cv::Mat_<_T> tmp_r_vec(r_vec), tmp_r_mat;
    cv::Rodrigues(tmp_r_vec, tmp_r_mat);
    openCv2Eigen<_T, 3, 3>(tmp_r_mat, r_mat);
  }

  template<typename _T>
  void angleAxis2RotMat(const cv::Vec<_T, 3> &r_vec, Eigen::Matrix<_T, 3, 3> &r_mat) {
    cv::Mat_<_T> tmp_r_vec(r_vec), tmp_r_mat;
    cv::Rodrigues(tmp_r_vec, tmp_r_mat);
    openCv2Eigen<_T, 3, 3>(tmp_r_mat, r_mat);
  }

  template<typename _T>
  void exp2TransfMat(const cv::Mat &r_vec, const cv::Mat &t_vec, cv::Mat &g_mat) {
    cv::Mat_<_T> tmp_t_vec(t_vec), r_mat;
    angleAxis2RotMat<_T>(r_vec, r_mat);

    g_mat = (cv::Mat_<_T>(4, 4)
        << r_mat(0, 0), r_mat(0, 1), r_mat(0, 2), tmp_t_vec(0, 0),
        r_mat(1, 0), r_mat(1, 1), r_mat(1, 2), tmp_t_vec(1, 0),
        r_mat(2, 0), r_mat(2, 1), r_mat(2, 2), tmp_t_vec(2, 0),
        0, 0, 0, 1);
  }

  template<typename _T>
  void transfMat2Exp(const cv::Mat &g_mat, cv::Mat &r_vec, cv::Mat &t_vec) {
    cv::Mat_<_T> tmp_g_mat(g_mat);
    cv::Mat_<_T> r_mat = (cv::Mat_<_T>(3, 3)
        << tmp_g_mat(0, 0), tmp_g_mat(0, 1), tmp_g_mat(0, 2),
        tmp_g_mat(1, 0), tmp_g_mat(1, 1), tmp_g_mat(1, 2),
        tmp_g_mat(2, 0), tmp_g_mat(2, 1), tmp_g_mat(2, 2));

    tfutils::rotMat2AngleAxis<_T>(r_mat, r_vec);
    t_vec = (cv::Mat_<_T>(3, 1) << tmp_g_mat(0, 3), tmp_g_mat(1, 3), tmp_g_mat(2, 3));
  }

  template<typename _T>
  void transfMat2RotTras(const cv::Mat &g_mat, cv::Mat &r_vec, cv::Mat &t_vec) {
    cv::Mat_<_T> tmp_g_mat(g_mat);
    r_vec = (cv::Mat_<_T>(3, 3)
        << tmp_g_mat(0, 0), tmp_g_mat(0, 1), tmp_g_mat(0, 2),
        tmp_g_mat(1, 0), tmp_g_mat(1, 1), tmp_g_mat(1, 2),
        tmp_g_mat(2, 0), tmp_g_mat(2, 1), tmp_g_mat(2, 2));

    t_vec = (cv::Mat_<_T>(3, 1) << tmp_g_mat(0, 3), tmp_g_mat(1, 3), tmp_g_mat(2, 3));
  }
}

#endif //ST_HANDEYE_UTILS_H
