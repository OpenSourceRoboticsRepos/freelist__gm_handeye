//
// Created by freelist on 26/07/22.
//
#include <opencv2/opencv.hpp>
//#include <opencv2/sfm/fundamental.hpp>
#include <boost/filesystem.hpp>
#include <boost/program_options.hpp>

#include <Eigen/Geometry>
#include <st_handeye/st_handeye.hpp>

#include <chrono>
#include <random>

using namespace std;
using namespace cv;
namespace ch = std::chrono;
namespace fs = boost::filesystem;
namespace po = boost::program_options;

int main( int argc, char **argv )
{
  string app_name(argv[0]);
  bool debug = false;
  bool verbose = false;
  bool show_result = false;
  double add_noise = false;

  string config_filepath;
  AppConfig app_cfg;

  int seed = 281094;
  double vnoise, tnoise, rnoise;
  vnoise = tnoise = rnoise = 0.0;

  //std::cout << "Starting Code" << std::endl;

  po::options_description desc("OPTIONS");
  desc.add_options()
      ("help,h", "Print this help messages")
      ("config,c", po::value<string>(&config_filepath)->required(),
       "Config Yaml File Path")
      ("debug,d", "Use debug mode")
      ("verbose,v", "Use verbose mode")
      ("noise,n", "Add noise to Experiments")
      ("result,r", "Use debug mode for Results")
      ("vnoise,vn", po::value<double>(&vnoise)->default_value(0.0) ,"Visual Noise")
      ("tnoise,tn", po::value<double>(&tnoise)->default_value(0.0),"Translation Noise")
      ("rnoise,rn", po::value<double>(&rnoise)->default_value(0.0),"Rotation Noise")
      ("seed,s", po::value<int>(&seed)->default_value(281094), "Seed");

  po::variables_map vm;
  try
  {
    po::store(po::parse_command_line(argc, argv, desc), vm);
    if (vm.count("help"))
    {
      cout << "USAGE: " << app_name << " OPTIONS"
           << endl << endl << desc;
      return 0;
    }
    if (vm.count("debug"))
      debug = true;
    if (vm.count("verbose"))
      verbose = true;
    if (vm.count("result"))
      show_result = true;
    if (vm.count("noise"))
      add_noise = true;
    
    po::notify(vm);
  }
  catch (boost::program_options::required_option &e)
  {
    cerr << "ERROR: " << e.what() << endl << endl;
    return -1;
  }
  catch (boost::program_options::error &e)
  {
    cerr << "ERROR: " << e.what() << endl << endl;
    return -1;
  }

  std::mt19937 mt(seed);
  srand(mt());

  ch::steady_clock::time_point reading_data_time_begin = ch::steady_clock::now();

  if (vnoise==0.0 && tnoise==0.0 && rnoise==0.0)
    add_noise = false;

  if (verbose) cout << "Reading app config from: " << config_filepath << endl;
  readAppConfigFile(config_filepath, app_cfg);

  //Reading Images
  int num_cameras = app_cfg.camera_vector.size();  
  int num_imgs = 134;

  //Reading Poses (just once - all the cameras share the same list of poses)
  if (verbose) cout << "### Reading Robot Poses ..." << endl;
  int ref_camera = 0;
  fs::path poses_filepath(app_cfg.camera_vector[ref_camera].poses_filepath);
  vector<string> poses_filepath_list;
  retrieveFilesInDir(poses_filepath, poses_filepath_list, true);
  int tot_num_poses = poses_filepath_list.size();
  vector<Mat> robot_poses_mat_vec(tot_num_poses), robot_poses_r_vec(tot_num_poses), robot_poses_t_vecs(tot_num_poses);
  vector<Eigen::Isometry3d> handPoses(tot_num_poses);
  double rot_stddev = app_cfg.noise_vector[0].noise_tras + rnoise;
  double trans_stddev = app_cfg.noise_vector[0].noise_rot + tnoise;
  for (int i=0; i<tot_num_poses; ++i)
  {
    // Reading the poses
    readPoseFromCSV(poses_filepath_list[i], robot_poses_mat_vec[i], ' ');
    processSpiritPose(robot_poses_mat_vec[i], 1.0, false);
    cvmat2isometry(robot_poses_mat_vec[i], handPoses[i]);
    
    // Injecting noise to the measurments
    if ( add_noise )
    {
      // Noise factors of the simulation
      Eigen::Isometry3d world2hand_noise = Eigen::Isometry3d::Identity();
      Eigen::Vector3d transvec = (Eigen::Vector3d::Random() - Eigen::Vector3d::Ones() * 0.5).normalized();
      Eigen::Vector3d rotaxis = (Eigen::Vector3d::Random() - Eigen::Vector3d::Ones() * 0.5).normalized();
      world2hand_noise.translation() = transvec * std::normal_distribution<>(0.0, trans_stddev)(mt);
      double angle = std::normal_distribution<>(0.0, rot_stddev)(mt) * M_PI / 180.0;
      world2hand_noise.linear() = Eigen::AngleAxisd(angle, rotaxis).toRotationMatrix();
    
      if (debug) cout << "Original Pose : \n" << handPoses[i].matrix() << endl;
      if (debug) cout << "Noise : \n" << world2hand_noise.matrix() << endl;
      
      handPoses[i] = world2hand_noise * handPoses[i];
      auto world2hand_noise_cv = cv::Mat_<float>(4,4);
      isometry2cvmat(world2hand_noise, &world2hand_noise_cv);
      robot_poses_mat_vec[i] = world2hand_noise_cv * robot_poses_mat_vec[i];

      if (debug) cout << "Pose + Noise : \n" << handPoses[i].matrix() << endl;

    }
  }
  if (verbose) cout << " FINISHED\n" << endl;

  //Read Camera Matrices
  if (verbose) cout << "### Reading Camera Matrices ..." << endl;
  vector<PinholeCameraModel> cam_model_vector;
  for(int i=0; i<num_cameras; ++i)
  {
    PinholeCameraModel tmp_cam_model;
    fs::path camcalib_filepath(app_cfg.camera_vector[i].cam_calib_filepath);
    tmp_cam_model.readFromFile(camcalib_filepath.string());
    cam_model_vector.push_back(tmp_cam_model);
  }
  if (verbose) cout << " FINISHED\n" << endl;

  //Read Camera Initial Guesses
  if (verbose) cout << "### Reading H2E Initial Guesses ..." << endl;
  vector<Mat> h2e_initial_guess_vector;
  vector<Eigen::Isometry3d> camerasINworld, camerasINworld_inter;
  for(int i=0; i<num_cameras; ++i)
  {
    fs::path h2e_init_filepath(app_cfg.camera_vector[i].init_guess_filepath);
    Mat h2e_init_mat; Eigen::Isometry3d cameraINworld;
    readPoseFromCSV(h2e_init_filepath.string(), h2e_init_mat);
    h2e_initial_guess_vector.push_back(h2e_init_mat.clone());
    cvmat2isometry(h2e_init_mat, cameraINworld);
    camerasINworld.push_back(cameraINworld);
  }
  if (verbose) cout << " FINISHED\n" << endl;

  //Read Camera Ground Truth
  if (verbose) cout << "### Reading H2E Ground Truth ..." << endl;
  vector<Mat> h2e_gt_vector;
  for(int i=0; i<num_cameras; ++i)
  {
    fs::path h2e_gt_filepath(app_cfg.camera_vector[i].cam_gt_filepath);
    Mat h2e_gt_mat;
    readPoseFromCSV(h2e_gt_filepath.string(), h2e_gt_mat);
    h2e_gt_vector.push_back(h2e_gt_mat.clone());
  }
  if (verbose) cout << " FINISHED\n" << endl;

  //Read Board Initial Guess - assumes only 1 board exists in cfg file
  if (verbose) cout << "### Reading B2TCP Initial Guess ..." << endl;
  Mat tcp2board_init_mat; Eigen::Isometry3d boardINhand;
  fs::path tcp2board_init_filepath(app_cfg.board_vector[0].init_guess_filepath);
  readPoseFromCSV(tcp2board_init_filepath.string(), tcp2board_init_mat);
  cvmat2isometry(tcp2board_init_mat, boardINhand);
  if (verbose) cout << " FINISHED\n" << endl;

  ch::steady_clock::time_point reading_data_time_end = ch::steady_clock::now();
  if (verbose) cout << "\n################\nReading Data Time: " << ch::duration_cast<ch::seconds>(reading_data_time_end - reading_data_time_begin).count() << "[s]\n################\n" << std::endl;

  // Checkerboard detection
  ch::steady_clock::time_point corners_detection_time_begin = ch::steady_clock::now();
  Size board_size = app_cfg.board_vector[0].board_size;
  double square_size = app_cfg.board_vector[0].square_size;

  vector<vector<vector<Eigen::Vector2d>>> dtection_crs_eig;
  vector<vector<vector<Point2f>>> dtection_crs_cv;
  int mat_c2img[num_cameras][134];

  
  double visual_noise_stddev = app_cfg.noise_vector[0].noise_pix + vnoise;
  for ( int k = 0; k < num_cameras ; ++k )
  {
    if (verbose) cout << "### Detecting corners for Camera" << k << " ... " << endl;
    vector<vector<Eigen::Vector2d>> dtection_crs_eig_k;
    vector<vector<Point2f>> dtection_crs_cv_k;
    vector<bool> visible;

    string detect_path = app_cfg.camera_vector[k].detection_filepath + "/";
    for (int i = 0; i < num_imgs; ++i)
    {
      // Building name detected corners
      string name = "";
      double th = 0;
      for ( int zero_counter = 0; zero_counter < 4 ; ++zero_counter )
      {
        name = i >= th ? name : name + "0";
        th = th != 0 ? th * 10 : 10;
      }
      name = name + to_string(i) + ".txt";

      ifstream points(detect_path + name);
      string placeholder = "";

      // Extract corners from file
      vector<Point2f> img_pts;
      getline(points, placeholder);
      if ( placeholder == "1") // Corners Detected
      {
        string value = "";
        vector<Eigen::Vector2d> imgi_pts;
        while (getline(points, placeholder)) 
        {
            stringstream ss(placeholder);
            ss >> value; float px = stof(value);
            ss >> value; float py = stof(value);
            Point2f pt(px, py); 
            
            if (debug) cout << "-------------------" << endl;
            if (debug) cout << "Pt : " << pt << endl;

            if ( add_noise )
            {
              Eigen::Vector2d vnoise_dir = (Eigen::Vector2d::Random() - Eigen::Vector2d::Ones() * 0.5).normalized();
              vnoise_dir = vnoise_dir * std::normal_distribution<>(0.0, visual_noise_stddev)(mt);
              pt.x += vnoise_dir[0]; 
              pt.y += vnoise_dir[1];

              if (debug) cout << "Noise : [" << vnoise_dir[0] << ", " << vnoise_dir[1] << ")" << endl;
              if (debug) cout << "Pt + Noise : " << pt << endl;
            }
            imgi_pts.push_back(Eigen::Vector2d(pt.x, pt.y));
            img_pts.push_back(pt);
        }
        dtection_crs_eig_k.push_back(imgi_pts);
        dtection_crs_cv_k.push_back(img_pts);
        mat_c2img[k][i] = true;

      }
      else
      {
        vector<Eigen::Vector2d> imgi_pts;
        dtection_crs_eig_k.push_back(imgi_pts);
        dtection_crs_cv_k.push_back(img_pts);
        mat_c2img[k][i] = false;
        if (debug)
          cout << "Error in detecting corners with Image: " << i << endl;
      }
    }
    dtection_crs_eig.push_back(dtection_crs_eig_k);
    dtection_crs_cv.push_back(dtection_crs_cv_k);
    if (verbose) cout << "### Detecting corners for Camera" << k << " ... ";
    if (verbose) cout << "FINISHED\n" << endl;
  }
  ch::steady_clock::time_point corners_detection_time_end = ch::steady_clock::now();
  if (verbose) cout << "\n################\nCorners Detection Time: " << ch::duration_cast<ch::seconds>(corners_detection_time_end - corners_detection_time_begin).count() << "[s]\n################\n" << std::endl;

  if ( debug ) destroyAllWindows();

  // Get Corners in 3D board reference frame
  vector<Eigen::Vector3d> board_corners_3D_eig;
  vector<Point3f> board_corners_3D_inv;
  vector<Point3f> board_corners_3D = getBoardCornerPositions(board_size,square_size);
  for ( int i = board_corners_3D.size() - 1 ; i >= 0 ; --i )
  {
    Point3f p = board_corners_3D[i];
    board_corners_3D_eig.push_back(Eigen::Vector3d(p.x, p.y, p.z));
    board_corners_3D_inv.push_back(p);
  }

  // Extracting initial guess from solving PnP
  vector<vector<Eigen::Isometry3d>> bINcs_PnP, bINcs_PnP_inter;
  vector<vector<Mat>> bINcs_PnP_cv;
  for ( int k = 0 ; k < num_cameras ; ++k )
  {
    vector<Eigen::Isometry3d> bINc_PnP;
    vector<Mat> bINc_PnP_cv;
    for ( int i=0; i < num_imgs; ++i )
    {
      if ( mat_c2img[k][i] )
      {
        Mat rvec1, tvec1;
        solvePnP(board_corners_3D_inv, dtection_crs_cv[k][i], 
                cam_model_vector[k].cameraMatrix(), cam_model_vector[k].distorsionCoeff(),
                rvec1, tvec1);
        vector<Point2f> rpj_c;
        projectPoints (Mat(board_corners_3D_inv), rvec1, tvec1, 
                      cam_model_vector[k].cameraMatrix(),
                      cam_model_vector[k].distorsionCoeff(), rpj_c);

        cv::Mat boardINCamera_PNP;
        Eigen::Isometry3d boardINcamera;
        tfutils::exp2TransfMat<float>(rvec1, tvec1, boardINCamera_PNP);
        cvmat2isometry(boardINCamera_PNP, boardINcamera);
        bINc_PnP.push_back(boardINcamera);
        bINc_PnP_cv.push_back(boardINCamera_PNP);
      }
      else
      {
        bINc_PnP.push_back(Eigen::Isometry3d::Identity());
        bINc_PnP_cv.push_back(cv::Mat_<float>(4, 4));
      }
    }
    bINcs_PnP.push_back(bINc_PnP);
    bINcs_PnP_cv.push_back(bINc_PnP_cv);
  }

  // Extract inter-measurments between cameras that see
  // the board at the same time
  vector<vector<vector<Eigen::Isometry3d>>> callINcall_PnP;
  bool adj_mat[5][5][134];
  for ( int k = 0 ; k < num_cameras ; ++k )
  {
    vector<vector<Eigen::Isometry3d>> tf_c1call;
    for ( int kk = k; kk < num_cameras; ++kk)
    {
      vector<Eigen::Isometry3d> tf_c1c2;
      for ( int i=0; i < num_imgs; ++i )
      {
        if ( mat_c2img[k][i] && mat_c2img[kk][i] )
        {
          auto c1 = bINcs_PnP[k][i];
          auto c2 = bINcs_PnP[kk][i];
          tf_c1c2.push_back(c1 * c2.inverse());
          adj_mat[k][kk][i] = true;
        }
        else
        {
          tf_c1c2.push_back(Eigen::Isometry3d::Identity());
          adj_mat[k][kk][i] = false;
        }

      }
      tf_c1call.push_back(tf_c1c2);
    }
    callINcall_PnP.push_back(tf_c1call);
  }

  /* OPTIMIZATION OF THE POSES USING MULTI-GRAPH */
  
  st_handeye_dual::OptimizationParams params;
  params.num_iterations = 300;
  params.solver_name = "lm_var_cholmod";
  params.robust_kernel_projection = "Huber";
  params.robust_kernel_handpose = "Huber";
  if (verbose) params.verbose = true;

  ch::steady_clock::time_point optimization_time_begin = ch::steady_clock::now();
  Eigen::Isometry3d boardINhand_inter;
  st_handeye_dual::spatial_calibration_graph(cam_model_vector, 
                                             board_corners_3D_eig,
                                             handPoses, 
                                             dtection_crs_eig,
                                             camerasINworld_inter,
                                             camerasINworld, 
                                             boardINhand_inter,
                                             boardINhand,
                                             bINcs_PnP_inter,
                                             bINcs_PnP, 
                                             callINcall_PnP, 
                                             adj_mat, params);
  ch::steady_clock::time_point optimization_time_end = ch::steady_clock::now();
  //std::cout << "\n################\nOptimization Time: " << ch::duration_cast<ch::seconds>(optimization_time_end - optimization_time_begin).count() << "[s]\n################\n" << std::endl;
  /**/

  // Evaluation Part
  bool do_optim = false;
  auto binh = cv::Mat_<float>(4,4);
  auto binh_inter = cv::Mat_<float>(4,4);
  isometry2cvmat(boardINhand, &binh);
  isometry2cvmat(boardINhand_inter, &binh_inter);
  //std::cout << "Board in Hand Opt = \n" << binh << std::endl;

  float tot_avg_rpj = 0.0;
  double avg_terror = 0.0;
  double avg_rerror = 0.0;
  double avg_terror_inter = 0.0;
  double avg_rerror_inter = 0.0;

  float tot_avg_rpj_TSAI = 0.0;
  float tot_avg_rpj_PARK = 0.0;
  float tot_avg_rpj_HORAUD = 0.0;
  float tot_avg_rpj_ANDREFF = 0.0;
  float tot_avg_rpj_DANIILIDIS = 0.0;
  float tot_avg_rpj_SHAH = 0.0;
  float tot_avg_rpj_LI = 0.0;

  double avg_terror_TSAI = 0.0;
  double avg_terror_PARK = 0.0;
  double avg_terror_HORAUD = 0.0;
  double avg_terror_ANDREFF = 0.0;
  double avg_terror_DANIILIDIS = 0.0;
  double avg_terror_SHAH = 0.0;
  double avg_terror_LI = 0.0;

  double avg_rerror_TSAI = 0.0;
  double avg_rerror_PARK = 0.0;
  double avg_rerror_HORAUD = 0.0;
  double avg_rerror_ANDREFF = 0.0;
  double avg_rerror_DANIILIDIS = 0.0;
  double avg_rerror_SHAH = 0.0;
  double avg_rerror_LI = 0.0;


  for ( int k = 0 ; k < num_cameras ; ++k )
  {

    auto cinw_opt = cv::Mat_<float>(4,4);
    auto cinw_inter = cv::Mat_<float>(4,4);
    isometry2cvmat(camerasINworld[k], &cinw_opt);
    isometry2cvmat(camerasINworld_inter[k], &cinw_inter);  
    //std::cout << "Camera in World Opt = \n" << cinw_opt << std::endl;
    float cam_avg_rpj = 0.0;
    int cam_img_ctr = 0;
    float cam_avg_rpj_TSAI = 0.0;
    float cam_avg_rpj_PARK = 0.0;
    float cam_avg_rpj_HORAUD = 0.0;
    float cam_avg_rpj_ANDREFF = 0.0;
    float cam_avg_rpj_DANIILIDIS = 0.0;
    float cam_avg_rpj_SHAH = 0.0;
    float cam_avg_rpj_LI = 0.0;

    vector<int> ids;
    for (int i=0; i < num_imgs; ++i)
    {
      if ( mat_c2img[k][i] )
      {
        ids.push_back(i);
        cam_img_ctr += 1;
        Mat_<float> total_transf_init, total_transf_opt, total_transf_inter;
        total_transf_init = h2e_initial_guess_vector[k].inv() * robot_poses_mat_vec[i] * tcp2board_init_mat;
        total_transf_opt = cinw_opt.inv() * robot_poses_mat_vec[i] * binh;
        total_transf_inter = cinw_inter.inv() * robot_poses_mat_vec[i] * binh_inter;
        /* Is this unfair? Chiedere a Daniele! 
        isometry2cvmat(bINcs_PnP[k][i], &total_transf_opt);
        /**/ 
        Mat total_transf_r_vec_init, total_transf_t_vec_init, 
            total_transf_r_vec_opt, total_transf_t_vec_opt,
            total_transf_r_vec_inter, total_transf_t_vec_inter;
        tfutils::transfMat2Exp<float>(total_transf_init,
                                      total_transf_r_vec_init, 
                                      total_transf_t_vec_init);
        tfutils::transfMat2Exp<float>(total_transf_opt,
                                      total_transf_r_vec_opt, 
                                      total_transf_t_vec_opt);
        tfutils::transfMat2Exp<float>(total_transf_inter,
                                      total_transf_r_vec_inter, 
                                      total_transf_t_vec_inter);

        vector<Point2f> crn_pts_rpj_init, crn_pts_rpj_opt, crn_pts_rpj_inter;
        projectPoints (Mat(board_corners_3D_inv), total_transf_r_vec_init, total_transf_t_vec_init, 
                      cam_model_vector[k].cameraMatrix(),
                      cam_model_vector[k].distorsionCoeff(), crn_pts_rpj_init);
        projectPoints (Mat(board_corners_3D_inv), total_transf_r_vec_opt, total_transf_t_vec_opt, 
                      cam_model_vector[k].cameraMatrix(),
                      cam_model_vector[k].distorsionCoeff(), crn_pts_rpj_opt);
        projectPoints (Mat(board_corners_3D_inv), total_transf_r_vec_inter, total_transf_t_vec_inter, 
                      cam_model_vector[k].cameraMatrix(),
                      cam_model_vector[k].distorsionCoeff(), crn_pts_rpj_inter);
        
        float rpj = computeReprjError(dtection_crs_cv[k][i], crn_pts_rpj_opt);
        cam_avg_rpj += rpj;
      }
    }

    // OTHERS METHODS CODE - START
    vector<Mat_<float>> R_gripper2base_vector(cam_img_ctr);
    vector<Mat_<float>> T_gripper2base_vector(cam_img_ctr);
    vector<Mat_<float>> R_gripper2base_vector_inv(cam_img_ctr);
    vector<Mat_<float>> T_gripper2base_vector_inv(cam_img_ctr);

    vector<Mat_<float>> R_target2cam_vector(cam_img_ctr);
    vector<Mat_<float>> T_target2cam_vector(cam_img_ctr);
    vector<Mat_<float>> R_target2cam_vector_inv(cam_img_ctr);
    vector<Mat_<float>> T_target2cam_vector_inv(cam_img_ctr);

    for (int i=0; i<cam_img_ctr; ++i)
    {
      Mat_<float> r_vec_tmp, t_vec_tmp;

      // non vorrei sbagliarmi ma OpenCV vuole l'inversa della posa robot che usiamo noi ... TODO - VERIFICARE
      Mat r_pose = robot_poses_mat_vec[ids[i]]; //* tcp2board_init_mat;
      tfutils::transfMat2RotTras<float>(r_pose.inv(), r_vec_tmp, t_vec_tmp);
      R_gripper2base_vector[i] = r_vec_tmp.clone();
      T_gripper2base_vector[i] = t_vec_tmp.clone();
      tfutils::transfMat2RotTras<float>(r_pose, r_vec_tmp, t_vec_tmp);
      R_gripper2base_vector_inv[i] = r_vec_tmp.clone();
      T_gripper2base_vector_inv[i] = t_vec_tmp.clone();

      tfutils::transfMat2RotTras<float>(bINcs_PnP_cv[k][ids[i]], r_vec_tmp, t_vec_tmp);
      R_target2cam_vector[i] = r_vec_tmp.clone();
      T_target2cam_vector[i] = t_vec_tmp.clone();
      tfutils::transfMat2RotTras<float>(bINcs_PnP_cv[k][ids[i]].inv(), r_vec_tmp, t_vec_tmp);
      R_target2cam_vector_inv[i] = r_vec_tmp.clone();
      T_target2cam_vector_inv[i] = t_vec_tmp.clone();
    }

    for (int i=0; i<cam_img_ctr; ++i)
    {
      Mat_<float> r_vec_tmp, t_vec_tmp;

      // non vorrei sbagliarmi ma OpenCV vuole l'inversa della posa robot che usiamo noi ... TODO - VERIFICARE
      Mat r_pose = robot_poses_mat_vec[ids[i]]; //* tcp2board_init_mat;
      tfutils::transfMat2RotTras<float>(r_pose.inv(), r_vec_tmp, t_vec_tmp);
      R_gripper2base_vector[i] = r_vec_tmp.clone();
      T_gripper2base_vector[i] = t_vec_tmp.clone();

      tfutils::transfMat2RotTras<float>(bINcs_PnP_cv[k][ids[i]], r_vec_tmp, t_vec_tmp);
      R_target2cam_vector[i] = r_vec_tmp.clone();
      T_target2cam_vector[i] = t_vec_tmp.clone();
    }

    Mat_<float> R_handeye0, T_handeye0, mat_handeye0;
    R_handeye0 = (Mat_<float>(3,3) << 1, 0, 0,
                                                0, 1, 0,
                                                0, 0, 1);
    T_handeye0 = (Mat_<float>(3,1) << 0, 0, 0);
    cv::calibrateHandEye(R_gripper2base_vector, T_gripper2base_vector,
                         R_target2cam_vector, T_target2cam_vector,
                         R_handeye0, T_handeye0, CALIB_HAND_EYE_TSAI);
    
    Mat_<float> r_vec;
    tfutils::rotMat2AngleAxis<float>(R_handeye0, r_vec);
    tfutils::exp2TransfMat<float>(r_vec, T_handeye0, mat_handeye0);
    if (verbose) cout << "TSAI - Camera " << k << " handeye: " << endl;
    if (debug) cout << mat_handeye0 << endl << endl;
    Mat tcp2board_opt_mat = robot_poses_mat_vec[ids[0]].inv() * mat_handeye0 * bINcs_PnP_cv[k][ids[0]]; 
    if (debug) cout << "Camera OPT-TCP2BOARD : T: \n" << tcp2board_opt_mat << endl;
    for (int i=0; i<cam_img_ctr; ++i)
    {
      Mat_<float> total_transf_TSAI;
      total_transf_TSAI = mat_handeye0.inv() * robot_poses_mat_vec[ids[i]] * tcp2board_opt_mat;
      Mat_<float> total_transf_r_vec_TSAI, total_transf_t_vec_TSAI;
      tfutils::transfMat2Exp<float>(total_transf_TSAI,
                                    total_transf_r_vec_TSAI,
                                    total_transf_t_vec_TSAI);
      vector<Point2f> crn_pts_rpj_TSAI;
      projectPoints (Mat(board_corners_3D_inv), total_transf_r_vec_TSAI, total_transf_t_vec_TSAI,
                     cam_model_vector[k].cameraMatrix(),
                     cam_model_vector[k].distorsionCoeff(), crn_pts_rpj_TSAI);
      float rpj_TSAI = computeReprjError(dtection_crs_cv[k][ids[i]], crn_pts_rpj_TSAI);
      cam_avg_rpj_TSAI += rpj_TSAI;
    }
    cam_avg_rpj_TSAI = cam_avg_rpj_TSAI/(1.0*cam_img_ctr);
    tot_avg_rpj_TSAI += cam_avg_rpj_TSAI;
    // Compute GT errors
    Mat t_optim = mat_handeye0.col(3);
    Mat t_gt = h2e_gt_vector[k].col(3);
    float t_error = norm(t_gt, t_optim, NORM_L2);
    avg_terror_TSAI += t_error;
    Mat r_optim = mat_handeye0(cv::Rect(0,0,3,3));
    Mat r_gt = h2e_gt_vector[k](cv::Rect(0,0,3,3));
    Mat rot_diff;
    subtract(r_gt, r_optim, rot_diff);
    float r_error_frobenius = frobeniusNorm(rot_diff);
    avg_rerror_TSAI += r_error_frobenius;

    Mat_<float> R_handeye1, T_handeye1, mat_handeye1;
    R_handeye1 = (Mat_<float>(3,3) << 1, 0, 0,
        0, 1, 0,
        0, 0, 1);
    T_handeye1 = (Mat_<float>(3,1) << 0, 0, 0);
    cv::calibrateHandEye(R_gripper2base_vector, T_gripper2base_vector,
                         R_target2cam_vector, T_target2cam_vector,
                         R_handeye1, T_handeye1, CALIB_HAND_EYE_PARK);
    
    tfutils::rotMat2AngleAxis<float>(R_handeye1, r_vec);
    tfutils::exp2TransfMat<float>(r_vec, T_handeye1, mat_handeye1);
    if (verbose) cout << "PARK - Camera " << k << " handeye: " << endl;
    if (debug) cout << mat_handeye1 << endl << endl;
    tcp2board_opt_mat = robot_poses_mat_vec[ids[0]].inv() * mat_handeye1 * bINcs_PnP_cv[k][ids[0]];
    for (int i=0; i<cam_img_ctr; ++i)
    {
      Mat_<float> total_transf_PARK;
      total_transf_PARK = mat_handeye1.inv() * robot_poses_mat_vec[ids[i]] * tcp2board_opt_mat;
      Mat_<float> total_transf_r_vec_PARK, total_transf_t_vec_PARK;
      tfutils::transfMat2Exp<float>(total_transf_PARK,
                                    total_transf_r_vec_PARK,
                                    total_transf_t_vec_PARK);
      vector<Point2f> crn_pts_rpj_PARK;
      projectPoints (Mat(board_corners_3D_inv), total_transf_r_vec_PARK, total_transf_t_vec_PARK,
                     cam_model_vector[k].cameraMatrix(),
                     cam_model_vector[k].distorsionCoeff(), crn_pts_rpj_PARK);
      float rpj_PARK = computeReprjError(dtection_crs_cv[k][ids[i]], crn_pts_rpj_PARK);
      cam_avg_rpj_PARK += rpj_PARK;
    }
    cam_avg_rpj_PARK = cam_avg_rpj_PARK/(1.0*cam_img_ctr);
    tot_avg_rpj_PARK += cam_avg_rpj_PARK;
    // Compute GT errors
    t_optim = mat_handeye1.col(3);
    t_gt = h2e_gt_vector[k].col(3);
    t_error = norm(t_gt, t_optim, NORM_L2);
    avg_terror_PARK += t_error;
    r_optim = mat_handeye1(cv::Rect(0,0,3,3));
    r_gt = h2e_gt_vector[k](cv::Rect(0,0,3,3));
    rot_diff;
    subtract(r_gt, r_optim, rot_diff);
    r_error_frobenius = frobeniusNorm(rot_diff);
    avg_rerror_PARK += r_error_frobenius;

    Mat_<float> R_handeye2, T_handeye2, mat_handeye2;
    R_handeye2 = (Mat_<float>(3,3) << 1, 0, 0,
        0, 1, 0,
        0, 0, 1);
    T_handeye2 = (Mat_<float>(3,1) << 0, 0, 0);
    cv::calibrateHandEye(R_gripper2base_vector, T_gripper2base_vector,
                         R_target2cam_vector, T_target2cam_vector,
                         R_handeye2, T_handeye2, CALIB_HAND_EYE_HORAUD);
    
    tfutils::rotMat2AngleAxis<float>(R_handeye2, r_vec);
    tfutils::exp2TransfMat<float>(r_vec, T_handeye2, mat_handeye2);
    if (verbose) cout << "HORAUD - Camera " << k << " handeye: " << endl;
    if (verbose) cout << mat_handeye2 << endl << endl;
    tcp2board_opt_mat = robot_poses_mat_vec[ids[0]].inv() * mat_handeye2 * bINcs_PnP_cv[k][ids[0]];
    for (int i=0; i<cam_img_ctr; ++i)
    {
      Mat_<float> total_transf_HORAUD;
      total_transf_HORAUD = mat_handeye2.inv() * robot_poses_mat_vec[ids[i]] * tcp2board_opt_mat;
      Mat_<float> total_transf_r_vec_HORAUD, total_transf_t_vec_HORAUD;
      tfutils::transfMat2Exp<float>(total_transf_HORAUD,
                                    total_transf_r_vec_HORAUD,
                                    total_transf_t_vec_HORAUD);
      vector<Point2f> crn_pts_rpj_HORAUD;
      projectPoints (Mat(board_corners_3D_inv), total_transf_r_vec_HORAUD, total_transf_t_vec_HORAUD,
                     cam_model_vector[k].cameraMatrix(),
                     cam_model_vector[k].distorsionCoeff(), crn_pts_rpj_HORAUD);
      float rpj_HORAUD = computeReprjError(dtection_crs_cv[k][ids[i]], crn_pts_rpj_HORAUD);
      cam_avg_rpj_HORAUD += rpj_HORAUD;
    }
    if (verbose) cout << "Error here 1" << endl;
    cam_avg_rpj_HORAUD = cam_avg_rpj_HORAUD/(1.0*cam_img_ctr);
    tot_avg_rpj_HORAUD += cam_avg_rpj_HORAUD;
    // Compute GT errors
    t_optim = mat_handeye2.col(3);
    t_gt = h2e_gt_vector[k].col(3);
    t_error = norm(t_gt, t_optim, NORM_L2);
    avg_terror_HORAUD += t_error;
    r_optim = mat_handeye2(cv::Rect(0,0,3,3));
    r_gt = h2e_gt_vector[k](cv::Rect(0,0,3,3));
    rot_diff;
    subtract(r_gt, r_optim, rot_diff);
    r_error_frobenius = frobeniusNorm(rot_diff);
    avg_rerror_HORAUD += r_error_frobenius;

    if (verbose) cout << "Error here 2" << endl;
    Mat_<float> R_handeye3, T_handeye3, mat_handeye3;
    R_handeye3 = (Mat_<float>(3,3) << 1, 0, 0,
        0, 1, 0,
        0, 0, 1);
    T_handeye3 = (Mat_<float>(3,1) << 0, 0, 0);
    if (verbose) cout << "Error here 2 5" << endl;
    cv::calibrateHandEye(R_gripper2base_vector, T_gripper2base_vector,
                         R_target2cam_vector, T_target2cam_vector,
                         R_handeye3, T_handeye3, CALIB_HAND_EYE_ANDREFF);
    if (verbose) cout << "Error here 3" << endl;
    tfutils::rotMat2AngleAxis<float>(R_handeye3, r_vec);
    tfutils::exp2TransfMat<float>(r_vec, T_handeye3, mat_handeye3);
    if (verbose) cout << "ANDREFF - Camera " << k << " handeye: " << endl;
    if (verbose) cout << mat_handeye3 << endl << endl;
    tcp2board_opt_mat = robot_poses_mat_vec[ids[0]].inv() * mat_handeye3 * bINcs_PnP_cv[k][ids[0]];
    for (int i=0; i<cam_img_ctr; ++i)
    {
      Mat_<float> total_transf_ANDREFF;
      total_transf_ANDREFF = mat_handeye3.inv() * robot_poses_mat_vec[ids[i]] * tcp2board_opt_mat;
      Mat_<float> total_transf_r_vec_ANDREFF, total_transf_t_vec_ANDREFF;
      tfutils::transfMat2Exp<float>(total_transf_ANDREFF,
                                    total_transf_r_vec_ANDREFF,
                                    total_transf_t_vec_ANDREFF);
      vector<Point2f> crn_pts_rpj_ANDREFF;
      projectPoints (Mat(board_corners_3D_inv), total_transf_r_vec_ANDREFF, total_transf_t_vec_ANDREFF,
                     cam_model_vector[k].cameraMatrix(),
                     cam_model_vector[k].distorsionCoeff(), crn_pts_rpj_ANDREFF);
      float rpj_ANDREFF = computeReprjError(dtection_crs_cv[k][ids[i]], crn_pts_rpj_ANDREFF);
      cam_avg_rpj_ANDREFF += rpj_ANDREFF;
    }
    cam_avg_rpj_ANDREFF = cam_avg_rpj_ANDREFF/(1.0*cam_img_ctr);
    tot_avg_rpj_ANDREFF += cam_avg_rpj_ANDREFF;
    // Compute GT errors
    t_optim = mat_handeye3.col(3);
    t_gt = h2e_gt_vector[k].col(3);
    t_error = norm(t_gt, t_optim, NORM_L2);
    avg_terror_ANDREFF += t_error;
    r_optim = mat_handeye3(cv::Rect(0,0,3,3));
    r_gt = h2e_gt_vector[k](cv::Rect(0,0,3,3));
    rot_diff;
    subtract(r_gt, r_optim, rot_diff);
    r_error_frobenius = frobeniusNorm(rot_diff);
    avg_rerror_ANDREFF += r_error_frobenius;

    Mat_<float> R_handeye4, T_handeye4, mat_handeye4;
    R_handeye4 = (Mat_<float>(3,3) << 1, 0, 0,
        0, 1, 0,
        0, 0, 1);
    T_handeye4 = (Mat_<float>(3,1) << 0, 0, 0);
    cv::calibrateHandEye(R_gripper2base_vector, T_gripper2base_vector,
                         R_target2cam_vector, T_target2cam_vector,
                         R_handeye4, T_handeye4, CALIB_HAND_EYE_DANIILIDIS);
    tfutils::rotMat2AngleAxis<float>(R_handeye4, r_vec);
    tfutils::exp2TransfMat<float>(r_vec, T_handeye4, mat_handeye4);
    if (verbose) cout << "DANIILIDIS - Camera " << k << " handeye: " << endl;
    if (debug) cout << mat_handeye4 << endl << endl;
    tcp2board_opt_mat = robot_poses_mat_vec[ids[0]].inv() * mat_handeye4 * bINcs_PnP_cv[k][ids[0]];
    for (int i=0; i<cam_img_ctr; ++i)
    {
      Mat_<float> total_transf_DANIILIDIS;
      total_transf_DANIILIDIS = mat_handeye4.inv() * robot_poses_mat_vec[ids[i]] * tcp2board_opt_mat;
      Mat_<float> total_transf_r_vec_DANIILIDIS, total_transf_t_vec_DANIILIDIS;
      tfutils::transfMat2Exp<float>(total_transf_DANIILIDIS,
                                    total_transf_r_vec_DANIILIDIS,
                                    total_transf_t_vec_DANIILIDIS);
      vector<Point2f> crn_pts_rpj_DANIILIDIS;
      projectPoints (Mat(board_corners_3D_inv), total_transf_r_vec_DANIILIDIS, total_transf_t_vec_DANIILIDIS,
                     cam_model_vector[k].cameraMatrix(),
                     cam_model_vector[k].distorsionCoeff(), crn_pts_rpj_DANIILIDIS);
      float rpj_DANIILIDIS = computeReprjError(dtection_crs_cv[k][ids[i]], crn_pts_rpj_DANIILIDIS);
      cam_avg_rpj_DANIILIDIS += rpj_DANIILIDIS;
    }
    cam_avg_rpj_DANIILIDIS = cam_avg_rpj_DANIILIDIS/(1.0*cam_img_ctr);
    tot_avg_rpj_DANIILIDIS += cam_avg_rpj_DANIILIDIS;
    // Compute GT errors
    t_optim = mat_handeye4.col(3);
    t_gt = h2e_gt_vector[k].col(3);
    t_error = norm(t_gt, t_optim, NORM_L2);
    avg_terror_DANIILIDIS += t_error;
    r_optim = mat_handeye4(cv::Rect(0,0,3,3));
    r_gt = h2e_gt_vector[k](cv::Rect(0,0,3,3));
    rot_diff;
    subtract(r_gt, r_optim, rot_diff);
    r_error_frobenius = frobeniusNorm(rot_diff);
    avg_rerror_DANIILIDIS += r_error_frobenius;

    // OTHERS METHODS CODE - END

    // SHAH
    Mat_<float> R_handeye5, T_handeye5, mat_handeye5, R_board_world5, T_board_world5;
    cv::calibrateRobotWorldHandEye(R_target2cam_vector_inv, T_target2cam_vector_inv,
                                   R_gripper2base_vector, T_gripper2base_vector,
                                   R_handeye5, T_handeye5,
                                   R_board_world5, T_board_world5,
                                   cv::CALIB_ROBOT_WORLD_HAND_EYE_SHAH);

    tfutils::rotMat2AngleAxis<float>(R_handeye5, r_vec);
    tfutils::exp2TransfMat<float>(r_vec, T_handeye5, mat_handeye5);
    mat_handeye5 = mat_handeye5.inv();

    if (verbose) cout << "SHAH - Camera " << k << " handeye: " << endl;
    if (debug) cout << mat_handeye5 << endl << endl;
    tcp2board_opt_mat = robot_poses_mat_vec[ids[0]].inv() * mat_handeye5 * bINcs_PnP_cv[k][ids[0]];
    for (int i=0; i<cam_img_ctr; ++i)
    {
      Mat_<float> total_transf_SHAH;
      total_transf_SHAH = mat_handeye5.inv() * robot_poses_mat_vec[ids[i]] * tcp2board_opt_mat;
      Mat_<float> total_transf_r_vec_SHAH, total_transf_t_vec_SHAH;
      tfutils::transfMat2Exp<float>(total_transf_SHAH,
                                    total_transf_r_vec_SHAH,
                                    total_transf_t_vec_SHAH);
      vector<Point2f> crn_pts_rpj_SHAH;
      projectPoints (Mat(board_corners_3D_inv), total_transf_r_vec_SHAH, total_transf_t_vec_SHAH,
                     cam_model_vector[k].cameraMatrix(),
                     cam_model_vector[k].distorsionCoeff(), crn_pts_rpj_SHAH);
      float rpj_SHAH = computeReprjError(dtection_crs_cv[k][ids[i]], crn_pts_rpj_SHAH);
      cam_avg_rpj_SHAH += rpj_SHAH;
    }
    cam_avg_rpj_SHAH = cam_avg_rpj_SHAH/(1.0*cam_img_ctr);
    tot_avg_rpj_SHAH += cam_avg_rpj_SHAH;
    // Compute GT errors
    t_optim = mat_handeye5.col(3);
    t_gt = h2e_gt_vector[k].col(3);
    t_error = norm(t_gt, t_optim, NORM_L2);
    avg_terror_SHAH += t_error;
    r_optim = mat_handeye5(cv::Rect(0,0,3,3));
    r_gt = h2e_gt_vector[k](cv::Rect(0,0,3,3));
    rot_diff;
    subtract(r_gt, r_optim, rot_diff);
    r_error_frobenius = frobeniusNorm(rot_diff);
    avg_rerror_SHAH += r_error_frobenius;

    // LI
    Mat_<float> R_handeye6, T_handeye6, mat_handeye6, R_board_world6, T_board_world6;
    cv::calibrateRobotWorldHandEye(R_target2cam_vector_inv, T_target2cam_vector_inv,
                                   R_gripper2base_vector, T_gripper2base_vector,
                                   R_handeye6, T_handeye6,
                                   R_board_world6, T_board_world6,
                                   cv::CALIB_ROBOT_WORLD_HAND_EYE_LI);

    tfutils::rotMat2AngleAxis<float>(R_handeye6, r_vec);
    tfutils::exp2TransfMat<float>(r_vec, T_handeye6, mat_handeye6);
    mat_handeye6 = mat_handeye6.inv();

    if (verbose) cout << "LI - Camera " << k << " handeye: " << endl;
    if (debug) cout << mat_handeye6 << endl << endl;
    tcp2board_opt_mat = robot_poses_mat_vec[ids[0]].inv() * mat_handeye6 * bINcs_PnP_cv[k][ids[0]];
    for (int i=0; i<cam_img_ctr; ++i)
    {
      Mat_<float> total_transf_LI;
      total_transf_LI = mat_handeye6.inv() * robot_poses_mat_vec[ids[i]] * tcp2board_opt_mat;
      Mat_<float> total_transf_r_vec_LI, total_transf_t_vec_LI;
      tfutils::transfMat2Exp<float>(total_transf_LI,
                                    total_transf_r_vec_LI,
                                    total_transf_t_vec_LI);
      vector<Point2f> crn_pts_rpj_LI;
      projectPoints (Mat(board_corners_3D_inv), total_transf_r_vec_LI, total_transf_t_vec_LI,
                     cam_model_vector[k].cameraMatrix(),
                     cam_model_vector[k].distorsionCoeff(), crn_pts_rpj_LI);
      float rpj_LI = computeReprjError(dtection_crs_cv[k][ids[i]], crn_pts_rpj_LI);
      cam_avg_rpj_LI += rpj_LI;
    }
    cam_avg_rpj_LI = cam_avg_rpj_LI/(1.0*cam_img_ctr);
    tot_avg_rpj_LI += cam_avg_rpj_LI;
    // Compute GT errors
    t_optim = mat_handeye6.col(3);
    t_gt = h2e_gt_vector[k].col(3);
    t_error = norm(t_gt, t_optim, NORM_L2);
    avg_terror_LI += t_error;
    r_optim = mat_handeye6(cv::Rect(0,0,3,3));
    r_gt = h2e_gt_vector[k](cv::Rect(0,0,3,3));
    rot_diff;
    subtract(r_gt, r_optim, rot_diff);
    r_error_frobenius = frobeniusNorm(rot_diff);
    avg_rerror_LI += r_error_frobenius;
    // #############################################

    cam_avg_rpj = cam_avg_rpj/(1.0*cam_img_ctr);
    tot_avg_rpj += cam_avg_rpj;

    // Compute GT errors
    // for translation refined
    t_optim = cinw_opt.col(3);
    t_gt = h2e_gt_vector[k].col(3);
    t_error = norm(t_gt, t_optim, NORM_L2);
    avg_terror += t_error;

    // for translation non-refined
    t_optim = cinw_inter.col(3);
    t_error = norm(t_gt, t_optim, NORM_L2);
    avg_terror_inter += t_error;

    //std::cout << "Translation Error for Camera" << k << ": " << t_error << std::endl;
    // for rotation refined
    r_optim = cinw_opt(cv::Rect(0,0,3,3));
    r_gt = h2e_gt_vector[k](cv::Rect(0,0,3,3));
    // Frobenius
    rot_diff;
    subtract(r_gt, r_optim, rot_diff);
    r_error_frobenius = frobeniusNorm(rot_diff);
    avg_rerror += r_error_frobenius;

    //std::cout << "Rotation Error (Frobenius) for Camera" << k << ": " << r_error_frobenius << std::endl;
    // Hyperbolic
    Mat log_gt, log_optim;
    log(abs(r_gt), log_gt);
    log(abs(r_optim), log_optim);
    Mat log_diff;
    subtract(log_optim, log_gt, log_diff);
    float r_error_hyperbolic = frobeniusNorm(log_diff);

    // Geodesic/Riemannian
    Mat tmp_prod = r_gt.inv() * r_optim;
    Mat log_prod;
    log(abs(tmp_prod), log_prod);
    float r_error_geodesic = (1.0f / sqrt(2.0f)) * frobeniusNorm(log_prod);

    // for rotation non-refined
    Mat r_inter = cinw_inter(cv::Rect(0,0,3,3));
    
    // Frobenius
    subtract(r_gt, r_inter, rot_diff);
    r_error_frobenius = frobeniusNorm(rot_diff);
    avg_rerror_inter += r_error_frobenius;

  }

  //std::cout << "Average Reproj. Error for " << num_cameras << " Cameras: " << tot_avg_rpj/(1.0*num_cameras) << std::endl;

  avg_terror = avg_terror/num_cameras;
  avg_rerror = avg_rerror/num_cameras;

  avg_terror_inter = avg_terror_inter/num_cameras;
  avg_rerror_inter = avg_rerror_inter/num_cameras;

  if ( !(isnan(tot_avg_rpj_TSAI) || isnan(tot_avg_rpj_PARK) || isnan(tot_avg_rpj_HORAUD) ||
         isnan(tot_avg_rpj_ANDREFF) || isnan(tot_avg_rpj_DANIILIDIS) || isnan(tot_avg_rpj_SHAH) || isnan(tot_avg_rpj_LI)) )
  {
    cout << "Rpj. Error TSAI: " << tot_avg_rpj_TSAI / (1.0*num_cameras) << endl;
    cout << "Rpj. Error PARK: " << tot_avg_rpj_PARK / (1.0*num_cameras) << endl;
    cout << "Rpj. Error HORAUD: " << tot_avg_rpj_HORAUD / (1.0*num_cameras) << endl;
    cout << "Rpj. Error ANDREFF: " << tot_avg_rpj_ANDREFF / (1.0*num_cameras) << endl;
    cout << "Rpj. Error DANIILIDIS: " << tot_avg_rpj_DANIILIDIS / (1.0*num_cameras) << endl;
    cout << "Rpj. Error SHAH: " << tot_avg_rpj_SHAH / (1.0*num_cameras) << endl;
    cout << "Rpj. Error LI: " << tot_avg_rpj_LI / (1.0*num_cameras) << endl;
  }

  double avg_terror_TSAI_tot = avg_terror_TSAI / (1.0*num_cameras);
  avg_terror_TSAI_tot = isnan(avg_terror_TSAI_tot) ? -1.0 : avg_terror_TSAI_tot;
  double avg_terror_PARK_tot = avg_terror_PARK / (1.0*num_cameras);
  avg_terror_PARK_tot = isnan(avg_terror_PARK_tot) ? -1.0 : avg_terror_PARK_tot;
  double avg_terror_HORAUD_tot = avg_terror_HORAUD / (1.0*num_cameras);
  avg_terror_HORAUD_tot = isnan(avg_terror_HORAUD_tot) ? -1.0 : avg_terror_HORAUD_tot;
  double avg_terror_ANDREFF_tot = avg_terror_ANDREFF / (1.0*num_cameras);
  avg_terror_ANDREFF_tot = isnan(avg_terror_ANDREFF_tot) ? -1.0 : avg_terror_ANDREFF_tot;
  double avg_terror_DANIILIDIS_tot = avg_terror_DANIILIDIS / (1.0*num_cameras);
  avg_terror_DANIILIDIS_tot = isnan(avg_terror_DANIILIDIS_tot) ? -1.0 : avg_terror_DANIILIDIS_tot;
  double avg_terror_SHAH_tot = avg_terror_SHAH / (1.0*num_cameras);
  avg_terror_SHAH_tot = isnan(avg_terror_SHAH_tot) ? -1.0 : avg_terror_SHAH_tot;
  double avg_terror_LI_tot = avg_terror_LI / (1.0*num_cameras);
  avg_terror_LI_tot = isnan(avg_terror_LI_tot) ? -1.0 : avg_terror_LI_tot;

  double avg_rerror_TSAI_tot = avg_rerror_TSAI / (1.0*num_cameras);
  avg_rerror_TSAI_tot = isnan(avg_rerror_TSAI_tot) ? -1.0 : avg_rerror_TSAI_tot;
  double avg_rerror_PARK_tot = avg_rerror_PARK / (1.0*num_cameras);
  avg_rerror_PARK_tot = isnan(avg_rerror_PARK_tot) ? -1.0 : avg_rerror_PARK_tot;
  double avg_rerror_HORAUD_tot = avg_rerror_HORAUD / (1.0*num_cameras);
  avg_rerror_HORAUD_tot = isnan(avg_rerror_HORAUD_tot) ? -1.0 : avg_rerror_HORAUD_tot;
  double avg_rerror_ANDREFF_tot = avg_rerror_ANDREFF / (1.0*num_cameras);
  avg_rerror_ANDREFF_tot = isnan(avg_rerror_ANDREFF_tot) ? -1.0 : avg_rerror_ANDREFF_tot;
  double avg_rerror_DANIILIDIS_tot = avg_rerror_DANIILIDIS / (1.0*num_cameras);
  avg_rerror_DANIILIDIS_tot = isnan(avg_rerror_DANIILIDIS_tot) ? -1.0 : avg_rerror_DANIILIDIS_tot;
  double avg_rerror_SHAH_tot = avg_rerror_SHAH / (1.0*num_cameras);
  avg_rerror_SHAH_tot = isnan(avg_rerror_SHAH_tot) ? -1.0 : avg_rerror_SHAH_tot;
  double avg_rerror_LI_tot = avg_rerror_LI / (1.0*num_cameras);
  avg_rerror_LI_tot = isnan(avg_rerror_LI_tot) ? -1.0 : avg_rerror_LI_tot;

  std::cout << "terror_graph_multi " << avg_terror << " rerror_graph_multi " << avg_rerror
            << " terror_graph_single " << avg_terror_inter << " terror_graph_single " << avg_rerror_inter
            << " terror_TSAI " << avg_terror_TSAI_tot << " rerror_TSAI " << avg_rerror_TSAI_tot
            << " terror_PARK " << avg_terror_PARK_tot << " rerror_PARK " << avg_rerror_PARK_tot
            << " terror_HORAUD " << avg_terror_HORAUD_tot << " rerror_HORAUD " << avg_rerror_HORAUD_tot
            << " terror_ANDREFF " << avg_terror_ANDREFF_tot << " rerror_ANDREFF " << avg_rerror_ANDREFF_tot
            << " terror_DANIILIDIS " << avg_terror_DANIILIDIS_tot << " rerror_DANIILIDIS " << avg_rerror_DANIILIDIS_tot
            << " terror_SHAH " << avg_terror_SHAH_tot << " rerror_SHAH " << avg_rerror_SHAH_tot
            << " terror_LI " << avg_terror_LI_tot << " rerror_LI " << avg_rerror_LI_tot << " " << std::endl;

  return 0;
}
