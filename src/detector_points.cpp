#include <iostream>
#include <string>
#include <fstream>

#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>

#include <boost/filesystem.hpp>
#include <boost/program_options.hpp>

#include <st_handeye/st_handeye.hpp>

#include <chrono>
#include <random>

using namespace std;
using namespace cv;
namespace ch = std::chrono;
namespace fs = boost::filesystem;
namespace po = boost::program_options;

int main(int argc, char** argv)
{
    string app_name(argv[0]);
    string config_filepath;
    AppConfig app_cfg;

    po::options_description desc("OPTIONS");
    desc.add_options()
        ("help,h", "Print this help messages")
        ("config,c", po::value<string>(&config_filepath)->required(),
        "Config Yaml File Path");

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

    readAppConfigFile(config_filepath, app_cfg);

    //Reading Images
    int num_cameras = app_cfg.camera_vector.size();
    vector<vector<Mat> > all_imgs_vec;
    for(int i=0; i<num_cameras; ++i)
    {
        cout << "### Reading images for Camera" << i << " ..." << endl;
        cout << "Filepath: " << app_cfg.camera_vector[i].images_filepath << endl;
        fs::path images_filepath(app_cfg.camera_vector[i].images_filepath);
        vector<string> images_filepath_list;
        retrieveFilesInDir(images_filepath, images_filepath_list, true);
        int total_num_imgs_per_cam = images_filepath_list.size();
        vector<Mat> imgs_vec;
        for (int j=0;j<total_num_imgs_per_cam; ++j)
        imgs_vec.push_back(imread(images_filepath_list[j], IMREAD_UNCHANGED));
        all_imgs_vec.push_back(imgs_vec);
    }

    // Writing corners on file
    Size board_size = app_cfg.board_vector[0].board_size;
    for ( int k = 0; k < num_cameras ; ++k )
    {
        cout << "### Detecting corners for Camera" << k << " ... " << endl;
        string folder_dir = app_cfg.camera_vector[k].detection_filepath;
        for (int i = 0; i < all_imgs_vec[k].size(); ++i)
        {
            // Conversione su grayscale
            Mat tmp_img_gray;
            if ( all_imgs_vec[k][i].channels() == 3 )
                cvtColor ( all_imgs_vec[k][i], tmp_img_gray, cv::COLOR_BGR2GRAY );
            else if ( all_imgs_vec[k][i].channels() == 1 )
                tmp_img_gray = all_imgs_vec[k][i].clone();

            // Extract corners, otherwise return false
            vector<Point2f> img_pts;
            string name = "";
            double th = 0;
            for ( int zero_counter = 0; zero_counter < 4 ; ++zero_counter )
            {
                name = i >= th ? name : name + "0";
                th = th != 0 ? th * 10 : 10;
            }
            name = name + to_string(i) + ".txt";
            cout << "File name = " << folder_dir + "/" + name << endl;
            ofstream file_writer;
            file_writer.open(folder_dir + "/" + name);
            if (findCheckerboardCornersPyr ( tmp_img_gray, board_size, img_pts, 1 ) )
            {
                file_writer << 1;
                file_writer << "\n";
                for ( int j = 0; j < img_pts.size() ; ++j )
                {
                    file_writer << img_pts[j].x;
                    file_writer << " ";
                    file_writer << img_pts[j].y;
                    file_writer << "\n";
                }
                
            }
            else file_writer << 0;
            
            file_writer.close();
        
        }
        cout << "### Detecting corners for Camera" << k << " ... ";
        cout << "FINISHED\n" << endl;
    }
    
    return 0;
}