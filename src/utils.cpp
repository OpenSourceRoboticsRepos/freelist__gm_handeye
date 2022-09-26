//
// Created by freelist on 19/07/22.
//
#include "utils.h"

using namespace std;
using namespace cv;
using namespace boost::filesystem;

float frobeniusNorm(cv::Mat in_mat)
{
    // To store the sum of squares of the
    // elements of the given matrix
    float sumSq = 0;
    for (int i = 0; i < in_mat.rows; i++) {
        for (int j = 0; j < in_mat.cols; j++) {
            sumSq += pow(in_mat.at<float>(i, j), 2);
        }
    }

    // Return the square root of
    // the sum of squares
    float res = sqrt(sumSq);
    return res;
}

void readAppConfigFile(string& cfg_filepath, AppConfig& out_cfg)
{
  YAML::Node config = YAML::LoadFile(cfg_filepath);
  const YAML::Node& cameras_node = config["cameras"];
  const YAML::Node& boards_node = config["boards"];
  const YAML::Node& noise_node = config["noise"];

  // Read Cameras Parameters
  for (YAML::const_iterator it = cameras_node.begin(); it != cameras_node.end(); ++it) {
    const YAML::Node& camera = *it;
    CameraConfig tmp_cam;
    tmp_cam.id = camera["id"].as<int>();
    tmp_cam.images_filepath = camera["images"].as<std::string>();
    tmp_cam.poses_filepath = camera["poses"].as<std::string>();
    tmp_cam.detection_filepath = camera["detection"].as<std::string>();
    tmp_cam.cam_calib_filepath = camera["cam_calib"].as<std::string>();
    tmp_cam.init_guess_filepath = camera["init_guess"].as<std::string>();
    tmp_cam.cam_gt_filepath = camera["cam_gt"].as<std::string>();
    out_cfg.camera_vector.push_back(tmp_cam);
  }

  // Read Boards Parameters
  for (YAML::const_iterator it = boards_node.begin(); it != boards_node.end(); ++it) {
    const YAML::Node& board = *it;
    BoardConfig tmp_board;
    tmp_board.id = board["id"].as<int>();
    tmp_board.board_size = cv::Size(board["size_w"].as<int>(),board["size_h"].as<int>());
    tmp_board.square_size = board["square_size"].as<double>();
    tmp_board.init_guess_filepath = board["init_guess"].as<string>();
    out_cfg.board_vector.push_back(tmp_board);
  }

  //std::cout << "Error present in the new section" << std::endl;
  for (YAML::const_iterator it = noise_node.begin(); it != noise_node.end(); ++it) {
    const YAML::Node& noise = *it;
    NoiseConfig tmp_noise;
    tmp_noise.id = noise["id"].as<int>();
    tmp_noise.noise_tras = noise["translation_noise"].as<double>();
    tmp_noise.noise_rot = noise["rotation_noise"].as<double>();
    tmp_noise.noise_pix = noise["pixel_noise"].as<double>();
    out_cfg.noise_vector.push_back(tmp_noise);
  }
}

double computeReprjError(const vector<Point2f>& pts1, const vector<Point2f>& pts2)
{
  double reprj_error = -1.0;
  if (pts1.size() != pts2.size())
  {
    cout << "Error in computeReprjError: 2 vectors must be equal length" << endl;
  }
  else
  {
    reprj_error = 0.0;
    for (int i=0; i<pts1.size(); ++i)
      reprj_error += sqrt(pow(abs(pts1[i].x - pts2[i].x), 2) + pow(abs(pts1[i].y - pts2[i].y), 2));
    reprj_error = reprj_error / (1.0*pts1.size());
  }
  return reprj_error;
}

bool findCheckerboardCornersPyr ( cv::Mat img, cv::Size board_size, std::vector<cv::Point2f> &img_pts,
                                  int pyr_num_levels )
{
  bool corners_found = false;

  cv::Mat img_clone = img.clone();

  if (pyr_num_levels > 1)
  {
    float res_x = 1.0 / (1.0 * pyr_num_levels);
    float res_y = res_x;
    cv::resize(img_clone, img_clone, cv::Size(), res_x, res_y, cv::INTER_NEAREST);
  }

  if ( findChessboardCorners ( img_clone, board_size, img_pts,
                               cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_FAST_CHECK | cv::CALIB_CB_NORMALIZE_IMAGE ) ||
       findChessboardCorners ( img_clone, board_size, img_pts,
                               cv::CALIB_CB_ADAPTIVE_THRESH)  )
  {
    if( static_cast<int>( img_pts.size() ) == board_size.width*board_size.height )
    {
      corners_found = true;

      bool has_white_circle = true;
      if ( has_white_circle )
      {
        // Look for the white circle in the pattern corresponding to the origin of the reference frame
        std::vector<cv::Point2f> square_pts ( 4 ), square_img_pts ( 4 ), test_pts ( 5 ), test_img_pts ( 5 );

        square_pts[0] = cv::Point2f ( 0.0f, 0.0f );
        square_pts[1] = cv::Point2f ( 1.0f, 0.0f );
        square_pts[2] = cv::Point2f ( 0.0f, 1.0f );
        square_pts[3] = cv::Point2f ( 1.0f, 1.0f );

        square_img_pts[0] = img_pts[0];
        square_img_pts[1] = img_pts[1];
        square_img_pts[2] = img_pts[board_size.width];
        square_img_pts[3] = img_pts[board_size.width + 1];

        cv::Mat h1 = getPerspectiveTransform ( square_pts, square_img_pts );

        int n_pts = img_pts.size();
        square_img_pts[0] = img_pts[n_pts - board_size.width - 2];
        square_img_pts[1] = img_pts[n_pts - board_size.width - 1];
        square_img_pts[2] = img_pts[n_pts - 2];
        square_img_pts[3] = img_pts[n_pts - 1];

        cv::Mat h2 = getPerspectiveTransform ( square_pts, square_img_pts );

        test_pts[0] = cv::Point2f ( 0.5f, 0.5f );
        test_pts[1] = cv::Point2f ( 0.6f, 0.5f );
        test_pts[2] = cv::Point2f ( 0.4f, 0.5f );
        test_pts[3] = cv::Point2f ( 0.5f, 0.6f );
        test_pts[4] = cv::Point2f ( 0.5f, 0.4f );

        perspectiveTransform ( test_pts, test_img_pts, h1 );

        float score1 = 0.0f, score2 = 0.0f;

        for ( auto &p : test_img_pts )
        {
          score1 += img_clone.at<uchar> ( p.y, p.x );
        }

        perspectiveTransform ( test_pts, test_img_pts, h2 );

        for ( auto &p : test_img_pts )
        {
          score2 += img_clone.at<uchar> ( p.y, p.x );
        }

        if ( score2 > score1 )
        {
          std::reverse ( img_pts.begin(),img_pts.end() );
        }

      }

      if(pyr_num_levels > 1)
        for ( auto &p : img_pts )
        {
          p *= 1.0*pyr_num_levels;
        }
    }
  }
  if( !corners_found )
    img_pts.clear();

  return corners_found;
}

bool compareFilesWithoutExt(string& a, string& b)
{
  vector<string> tmp_split_a, tmp_split_b, tmp_a, tmp_b;
  boost::split(tmp_split_a,a,boost::is_any_of("/"));
  boost::split(tmp_split_b,b,boost::is_any_of("/"));
  boost::split(tmp_a,tmp_split_a[tmp_split_a.size()-1],boost::is_any_of("."));
  boost::split(tmp_b,tmp_split_b[tmp_split_b.size()-1],boost::is_any_of("."));
  int i1 = stoi(tmp_a[0]);
  int i2 = stoi(tmp_b[0]);
  return (i1 < i2);
}

void retrieveFilesInDir(path& input_p, vector<string >& out, bool sort_output)
{
  directory_iterator end_itr;
  for (directory_iterator itr(input_p); itr != end_itr; ++itr)
  {
    if (is_regular_file(itr->path())) {
      string current_file = itr->path().string();
      out.push_back(current_file);
    }
  }
  if(sort_output)
    std::sort(out.begin(), out.end(), compareFilesWithoutExt);
}

void isometry2cvmat(const Eigen::Isometry3d& iso_eig, cv::Mat_<float>* iso_cv)
{
    for ( int r = 0; r < 4 ; ++r )
        for ( int c = 0 ; c < 4; ++c )
          iso_cv->at<float>(r,c) = iso_eig(r, c);
}
void cvmat2isometry(const cv::Mat_<float>& iso_cv, Eigen::Isometry3d& iso_eig)
{
    for ( int r = 0; r < 4 ; ++r )
        for ( int c = 0 ; c < 4; ++c )
            iso_eig(r, c) = iso_cv.at<float>(r,c);
}

void readPoseFromCSV(const string& input_path, Mat& out_mat, char delim)
{
  std::ifstream inputfile(input_path);
  string current_line;
  vector< vector<float> > all_data;
  while(getline(inputfile, current_line)){
    vector<float> values;
    stringstream temp(current_line);
    string single_value;
    while(getline(temp,single_value,delim)){
      float f = stof(single_value.c_str());
      values.push_back(f);
    }
    all_data.push_back(values);
  }

  out_mat = Mat::zeros((int)all_data.size(), (int)all_data[0].size(), CV_32FC1);
  for(int rows = 0; rows < (int)all_data.size(); rows++){
    for(int cols= 0; cols< (int)all_data[0].size(); cols++){
      out_mat.at<float>(rows,cols) = all_data[rows][cols];
    }
  }
}

void processSpiritPose(Mat& pose_mat, float scale_t, bool invert)
{
  if (scale_t != 1.0)
  {
    pose_mat.at<float>(0,3) *= scale_t;
    pose_mat.at<float>(1,3) *= scale_t;
    pose_mat.at<float>(2,3) *= scale_t;
  }
  if (invert)
  {
    pose_mat = pose_mat.inv();
  }
}

vector<Point3f> getBoardCornerPositions (Size board_size, float square_size )
{
  vector<Point3f> object_points;
  object_points.reserve(board_size.width*board_size.height);
  for ( int i = 0; i < board_size.height; ++i )
  {
    for ( int j = 0; j < board_size.width; ++j )
    {
      object_points.push_back ( Point3f ( float ( j*square_size ), float ( i*square_size ), 0 ) );
    }
  }
  return object_points;
}

void getBoardPose(const cv::Mat& camera_matrix, const cv::Mat& dist_coeffs,
                  cv::Size board_size, float square_size, const vector<Point2f>& image_points,
                  vector<Point3f>& object_points,
                  cv::Mat &r_vec, cv::Mat &t_vec)
{
  vector<Point3f> corner_pos;

  corner_pos = getBoardCornerPositions(board_size, square_size);
  object_points.reserve ( corner_pos.size() );
  object_points.insert ( object_points.end(), corner_pos.begin(), corner_pos.end() );

  solvePnP ( object_points, image_points, camera_matrix, dist_coeffs, r_vec, t_vec );
}

void rottrals2isometrycv(const cv::Mat& rot_cv, 
                         const cv::Mat& t_cv,
                         cv::Mat& iso_cv)
{
  iso_cv = cv::Mat_<double>(4,4);
  for ( int r = 0; r < 4 ; ++r )
        for ( int c = 0 ; c < 4; ++c )
          iso_cv.at<double>(r,c) = 0.0;
  iso_cv.at<double>(3,3) = 1;

  // Inserting rotation
  for ( int r = 0; r < 3 ; ++r )
        for ( int c = 0 ; c < 3; ++c )
          iso_cv.at<double>(r,c) = rot_cv.at<double>(r,c);

  // Inserting translation
  for ( int r = 0; r < 3 ; ++r )
    iso_cv.at<double>(r,3) = t_cv.at<double>(r,0);
}