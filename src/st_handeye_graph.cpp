#include <iostream>
#include <g2o/stuff/macros.h>
#include <g2o/core/factory.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/linear_solver.h>
#include <g2o/core/sparse_optimizer.h>
#include <g2o/core/robust_kernel_factory.h>
#include <g2o/core/optimization_algorithm_factory.h>
#include <g2o/solvers/pcg/linear_solver_pcg.h>

#include <g2o/edge_board_transform.hpp>
#include <g2o/edge_chaineqwcbchb_transform.hpp>
#include <g2o/edge_projection_pinhole_simple.hpp>
#include <g2o/edge_PnP_bc.hpp>
#include <g2o/parameter_point_xyz.hpp>
#include <g2o/edge_chained_projection.hpp>
#include <g2o/types/slam3d/types_slam3d.h>
#include <g2o/types/slam3d_addons/types_slam3d_addons.h>

#include <g2o/core/batch_stats.h>
#include <g2o/core/g2o_core_api.h>
#include <g2o/core/optimizable_graph.h>
#include <g2o/core/sparse_block_matrix.h>

#include <st_handeye/st_handeye.hpp>

G2O_USE_OPTIMIZATION_LIBRARY(csparse)
G2O_USE_OPTIMIZATION_LIBRARY(cholmod)


namespace st_handeye_dual {

/**
 * @brief Reprojection error minimization-based hand-eye calibration with a pinhole camera
 */
class SpatialCalibration {
public:
    SpatialCalibration() {}
    ~SpatialCalibration() {}

    bool calibrate(const std::vector<PinholeCameraModel>& cameras_matrix, 
                   const std::vector<Eigen::Vector3d>& pattern_3d, 
                   const std::vector<Eigen::Isometry3d>& handsINworld, 
                   const PointsDetectionsList& pattern_2ds,
                   std::vector<Eigen::Isometry3d>& camerasINworld_inter,
                   std::vector<Eigen::Isometry3d>& camerasINworld,
                   Eigen::Isometry3d& boardINhand_inter, 
                   Eigen::Isometry3d& boardINhand,
                   std::vector<std::vector<Eigen::Isometry3d>>& bINcsvector_inter,
                   std::vector<std::vector<Eigen::Isometry3d>>& bINcsvector,
                   const std::vector<std::vector<std::vector<Eigen::Isometry3d>>>& callINcall_PnP,
                   bool adj_mat[5][5][134],
                   const OptimizationParams& params) {
        graph = nullptr;
        graph = initialize_graph(params.solver_name);
        if(!graph) {
            std::cerr << "failed to construct pose graph" << std::endl;
            return false;
        }
        g2o::RobustKernelFactory* kernel_factory = g2o::RobustKernelFactory::instance();

        if(!install_parameters(pattern_3d)) {
            std::cerr << "failed to install parameters" << std::endl;
            return false;
        }

        if (params.verbose) std::cout << "CurrentGraph := " << graph << std::endl;

        boardINhand_vertex = new g2o::VertexSE3();
        boardINhand_vertex->setEstimate(boardINhand); // cambiare il nome a boardINhand
        boardINhand_vertex->setId(graph->vertices().size());
        graph->addVertex(boardINhand_vertex);

        std::vector<g2o::VertexSE3*> csINw_vec;
        std::vector<std::vector<g2o::VertexSE3*>> bIncs;
        g2o::HyperGraph::EdgeSet other_edges;
        int offset = 0;
        for ( int k = 0; k < camerasINworld.size(); ++k)
        {
            // COMMON VERTICES
            cameraINworld_vertex = new g2o::VertexSE3();
            cameraINworld_vertex->setEstimate(camerasINworld[k]);
            cameraINworld_vertex->setId(graph->vertices().size());
            graph->addVertex(cameraINworld_vertex);
            csINw_vec.push_back(cameraINworld_vertex);
            
            g2o::VertexSE3* prev_boardINcamera;
            std::vector<g2o::VertexSE3*> boardINcamera_vertices;
            g2o::HyperGraph::EdgeSet all_adges;
            bool valid = false;
            for(int i=0; i < handsINworld.size(); i++) 
            {
                if ( adj_mat[k][k][i] )
                {
                    // Path of board in camera frame vertices
                    Eigen::Isometry3d boardINcamera = camerasINworld[k].inverse() * handsINworld[i] * boardINhand;
                    //Eigen::Isometry3d boardINcamera = bINcsvector[k][i];
                    g2o::VertexSE3* boardINcamera_vertex = new g2o::VertexSE3();
                    boardINcamera_vertex->setEstimate(boardINcamera);
                    boardINcamera_vertex->setId(graph->vertices().size());
                    graph->addVertex(boardINcamera_vertex);
                    boardINcamera_vertices.push_back(boardINcamera_vertex);

                    g2o::EdgePnP_BC* edge_PnP = new g2o::EdgePnP_BC();
                    edge_PnP->vertices()[0] = boardINcamera_vertex;
                    edge_PnP->setMeasurement(bINcsvector[k][i]);

                    // Information matrix, need to decided how to set it
                    Eigen::MatrixXd handeye_inf = Eigen::MatrixXd::Identity(6, 6);
                    handeye_inf.topLeftCorner(3, 3) *= 10000;
                    handeye_inf.bottomRightCorner(3, 3) *= 10000;

                    edge_PnP->setInformation(handeye_inf);
                    edge_PnP->setId(graph->edges().size() + offset);
                    graph->addEdge(edge_PnP);
                    all_adges.insert(edge_PnP);

                    // Constraint for Transf between Vi and V_(i+1)
                    /* EXTRA CONSTRAINT NO KENJI */
                    if ( valid )
                    {
                        g2o::EdgeBoardToBoardTransform* b2bincamera_trans_edge = new g2o::EdgeBoardToBoardTransform();
                        b2bincamera_trans_edge->vertices()[0] = prev_boardINcamera;
                        b2bincamera_trans_edge->vertices()[1] = boardINcamera_vertex;
                        b2bincamera_trans_edge->vertices()[2] = boardINhand_vertex;
                        b2bincamera_trans_edge->setMeasurement(handsINworld[i - 1].inverse() * handsINworld[i]);

                        // Information matrix, need to decided how to set it
                        Eigen::MatrixXd handeye_inf = Eigen::MatrixXd::Identity(6, 6);
                        handeye_inf.topLeftCorner(3, 3) *= 1000000;
                        handeye_inf.bottomRightCorner(3, 3) *= 1000000;

                        b2bincamera_trans_edge->setInformation(handeye_inf);
                        b2bincamera_trans_edge->setId(graph->edges().size() + offset);
                        graph->addEdge(b2bincamera_trans_edge);
                        all_adges.insert(b2bincamera_trans_edge);
                        board2board_trans_edges.push_back(b2bincamera_trans_edge);

                        if(params.robust_kernel_handpose != "NONE") {
                            g2o::RobustKernel* kernel = kernel_factory->construct(params.robust_kernel_handpose);
                            if(kernel == nullptr) {
                                std::cerr << "invalid kernel name!!" << std::endl;
                                return false;
                            }
                            kernel->setDelta(params.robust_kernel_handpose_delta);
                            b2bincamera_trans_edge->setRobustKernel(kernel);
                        }
                    }/**/
            
                
                
                    // Constraints for Chain Equality   
                    g2o::EdgeChainEqWCBCHBTransform* chaineq_edge = new g2o::EdgeChainEqWCBCHBTransform();
                    chaineq_edge->vertices()[0] = boardINhand_vertex;
                    chaineq_edge->vertices()[1] = cameraINworld_vertex;
                    chaineq_edge->vertices()[2] = boardINcamera_vertex;
                    chaineq_edge->setMeasurement(handsINworld[i]);

                    // Information matrix, need to decided how to set it
                    double scale_trasl = 10000000;
                    double scale_rot = 10000000;
                    Eigen::MatrixXd chaineq_inf = Eigen::MatrixXd::Identity(6, 6);
                    chaineq_inf.topLeftCorner(3, 3) *= scale_trasl;
                    chaineq_inf.bottomRightCorner(3, 3) *= scale_rot;

                    chaineq_edge->setInformation(chaineq_inf);
                    chaineq_edge->setId(graph->edges().size() + offset);
                    graph->addEdge(chaineq_edge);
                    all_adges.insert(chaineq_edge);
                    other_edges.insert(chaineq_edge);

                    if(params.robust_kernel_handpose != "NONE") {
                            g2o::RobustKernel* kernel = kernel_factory->construct(params.robust_kernel_handpose);
                            if(kernel == nullptr) {
                                std::cerr << "invalid kernel name!!" << std::endl;
                                return false;
                            }
                            kernel->setDelta(params.robust_kernel_handpose_delta);
                            chaineq_edge->setRobustKernel(kernel);
                    }

                    //chaineq_edge->computeError();
                    //std::cout << "Chi2 Edge = " << chaineq_edge->chi2() << std::endl;

                    // projection edge
                    /**/
                    const auto& pattern_2d = pattern_2ds[k][i];
                    double scale_detection = 1;
                    g2o::HyperGraph::EdgeSet edges_bINc;
                    for(int j=0; j<pattern_2d.size(); j++) 
                    {
                        g2o::EdgeProjectionPinholeSimpleCH* projection_edge = new g2o::EdgeProjectionPinholeSimpleCH(cameras_matrix[k]);
                        projection_edge->setMeasurement(pattern_2d[j]);
                        projection_edge->setInformation(Eigen::Matrix2d::Identity() * scale_detection);
                        projection_edge->vertices()[0] = boardINcamera_vertex;
                        projection_edge->setParameterId(0, j); // Using point ( M-points )

                        projection_edge->setId(graph->edges().size() + offset);
                        graph->addEdge(projection_edge);

                        if(params.robust_kernel_projection != "NONE") {
                            g2o::RobustKernel* kernel = kernel_factory->construct(params.robust_kernel_projection);
                            if(kernel == nullptr) {
                                std::cerr << "invalid kernel name!!" << std::endl;
                                return false;
                            }
                            kernel->setDelta(params.robust_kernel_projection_delta);
                            projection_edge->setRobustKernel(kernel);
                        }
                        edges_bINc.insert(projection_edge);
                        all_adges.insert(projection_edge);

                    }
                    /***
                    graph->initializeOptimization(edges_bINc);
                    graph->setVerbose(true);
                    int iterations = graph->optimize(params.num_iterations);
                    graph->initializeOptimization(other_edges);
                    graph->setVerbose(true);
                    iterations = graph->optimize(params.num_iterations);
                    /**/              

                    // Updating previous vertex pointer
                    prev_boardINcamera = boardINcamera_vertex;
                    valid = true;
                }
                else 
                {
                    g2o::VertexSE3* boardINcamera_vertex = new g2o::VertexSE3();
                    boardINcamera_vertices.push_back(boardINcamera_vertex);
                }
            }   

            if (params.verbose) std::cout << "Optimizing camera #" << k << std::endl;
            graph->initializeOptimization(all_adges);
            graph->setVerbose(false);
            graph->optimize(params.num_iterations);
            //graph->optimize(30);
            bIncs.push_back(boardINcamera_vertices);
            all_adges.clear();
            if (params.verbose) std::cout << "End Optimization camera #" << k << std::endl;
        }

        if (params.verbose) std::cout << "optimizing N single cameras in parallel..." << std::endl;

        /*
        graph->initializeOptimization();
        graph->setVerbose(true);
        double chi2 = graph->chi2();
        int iterations = graph->optimize(params.num_iterations/2);
    

        std::cout << "iterations: " << iterations << "/" << params.num_iterations/2 << std::endl;
        std::cout << "chi2: (before)" << chi2 << " -> (after)" << graph->chi2() << std::endl;
        */
        // Storing intermidiate results
        boardINhand_inter = boardINhand_vertex->estimate();
        for ( int k = 0; k < camerasINworld.size() ; ++k )
        {
            camerasINworld_inter.push_back(csINw_vec[k]->estimate());
            
            std::vector<Eigen::Isometry3d> bINcvector;
            for ( int i = 0; i < bIncs[k].size(); ++i )
                bINcvector.push_back(bIncs[k][i]->estimate());
            
            bINcsvector_inter.push_back(bINcvector);
        }


        // Starting from next camera
        if (params.verbose) std::cout << "N cameras = " << camerasINworld.size() << std::endl;
        if ( camerasINworld.size() > 1 )
        {
            std::vector<g2o::VertexSE3*> c1INc2_vertices;
            //const std::vector<std::vector<std::vector<Eigen::Isometry3d>>>& callINcall_PnP,
            //const std::vector<std::vector<std::vector<bool>>>& adj_mat,
            for ( int k = 0; k < camerasINworld.size() - 1;  ++k )
            {
                // We can change it to different modalities based on the extremes :
                // Format (init, upper_bound)
                // Case1 ( 0, size ) --> Fully connected in both directions ( maybe useless)
                // Case2 (k+1, size) --> Fully connected in one direction ( best in my idea )
                // Case3 (k+1, k+2) --> Connecting only cameras that are next in the order
                // For each position add the new relation
                auto bINc = bIncs[k]; // Trajectory of boards for camera k
                for ( int kk = k + 1; kk < camerasINworld.size(); ++kk ) 
                {
                    // This is useful in the case of case1
                    if ( kk == k ) continue;

                    bool have_shared_vision = false;
                    for ( int counter = 0 ; counter < handsINworld.size() && !have_shared_vision; counter++)
                        have_shared_vision = adj_mat[k][kk][counter];

                    // If they dont have at least one image in common no vertex
                    if (!have_shared_vision) continue;

                    // Creation of relation between camera i and camera j
                    Eigen::Isometry3d c1INc2 = csINw_vec[kk]->estimate().inverse() * csINw_vec[k]->estimate();
                    g2o::VertexSE3* c1INc2_vertex = new g2o::VertexSE3();
                    c1INc2_vertex->setEstimate(c1INc2);  
                    c1INc2_vertex->setId(graph->vertices().size());
                    graph->addVertex(c1INc2_vertex);
                    c1INc2_vertices.push_back(c1INc2_vertex);

                    /**/
                    for ( int i = 0; i < handsINworld.size() ; ++i )
                    {
                        // If in the current pose they dont see same img
                        // then skip this edge
                        if ( !adj_mat[k][kk][i] ) continue;

                        // Detection of the other camera
                        const auto& pattern_2d = pattern_2ds[kk][i];
                        double scale_detection = 1;
                        for(int j=0; j<pattern_2d.size(); j++) 
                        {
                            g2o::EdgeChainedProjection* prj_edge = new g2o::EdgeChainedProjection(cameras_matrix[kk]);
                            prj_edge->setMeasurement(pattern_2d[j]);
                            prj_edge->setInformation(Eigen::Matrix2d::Identity() * scale_detection);
                            prj_edge->vertices()[0] = bINc[i];                            
                            prj_edge->vertices()[1] = c1INc2_vertex;
                            prj_edge->setParameterId(0, j); // Using point ( M-points )

                            prj_edge->setId(graph->edges().size() + offset);
                            graph->addEdge(prj_edge);

                            if(params.robust_kernel_projection != "NONE") {
                                g2o::RobustKernel* kernel = kernel_factory->construct(params.robust_kernel_projection);
                                if(kernel == nullptr) {
                                    std::cerr << "invalid kernel name!!" << std::endl;
                                    return false;
                                }
                                kernel->setDelta(params.robust_kernel_projection_delta);
                                prj_edge->setRobustKernel(kernel);
                            }
                        }
                    }
                    /**/
                }
            }
        }

        if (params.verbose) std::cout << "Refinment using intra relations..." << std::endl;

        graph->initializeOptimization();
        graph->setVerbose(false);

        double chi2 = graph->chi2();
        int iterations = graph->optimize(params.num_iterations);

        if (params.verbose) std::cout << "iterations: " << iterations << "/" << params.num_iterations << std::endl;
        if (params.verbose) std::cout << "chi2: (before)" << chi2 << " -> (after)" << graph->chi2() << std::endl;

        
        // Updating guesses after optimization
        boardINhand = boardINhand_vertex->estimate();
        bINcsvector.clear();
        
        for ( int k = 0; k < camerasINworld.size() ; ++k )
        {
            camerasINworld[k] = csINw_vec[k]->estimate();
            
            std::vector<Eigen::Isometry3d> bINcvector;
            for ( int i = 0; i < bIncs[k].size(); ++i )
                bINcvector.push_back(bIncs[k][i]->estimate());
            
            bINcsvector.push_back(bINcvector);
        }

        return true;
    }

private:
    g2o::SparseOptimizer* initialize_graph(const std::string& solver_name = "lm_var_cholmod") {
        g2o::SparseOptimizer* graph = new g2o::SparseOptimizer();

        //std::cout << "construct solver... " << std::flush;
        g2o::OptimizationAlgorithmFactory* solver_factory = g2o::OptimizationAlgorithmFactory::instance();
        g2o::OptimizationAlgorithmProperty solver_property;
        g2o::OptimizationAlgorithm* solver = solver_factory->construct(solver_name, solver_property);
        graph->setAlgorithm(solver);

        if (!graph->solver()) {
            std::cerr << std::endl;
            std::cerr << "error : failed to allocate solver!!" << std::endl;
            solver_factory->listSolvers(std::cerr);
            std::cerr << "-------------" << std::endl;
            std::cin.ignore(1);
            delete graph;
            return nullptr;
        }

        //std::cout << "done" << std::endl;
        return graph;
    }

    bool install_parameters(const std::vector<Eigen::Vector3d>& pattern_3d) {
        //std::cout << "installing parameters... " << std::flush;

        for(int i=0; i<pattern_3d.size(); i++) {
            g2o::ParameterPointXYZ* pt_param = new g2o::ParameterPointXYZ(pattern_3d[i]);
            pt_param->setId(i);
            if(!graph->addParameter(pt_param)) {
                return false;
            }
        }
        //std::cout << "done" << std::endl;
        return true;
    }
private:
    g2o::SparseOptimizer* graph;

    g2o::VertexSE3* cameraINworld_vertex;
    g2o::VertexSE3* boardINhand_vertex;
    std::vector<g2o::VertexSE3*> boardINcamera_vertices;

    std::vector<g2o::EdgeBoardToBoardTransform*> board2board_trans_edges;
};


bool spatial_calibration_graph (
    const std::vector<PinholeCameraModel>& cameras_matrix,
    const std::vector<Eigen::Vector3d>& pattern_3d,
    const std::vector<Eigen::Isometry3d>& world2hands,
    const PointsDetectionsList& pattern_2ds,
    std::vector<Eigen::Isometry3d>& camerasINworld_inter,
    std::vector<Eigen::Isometry3d>& camerasINworld,
    Eigen::Isometry3d& boardINhand_inter, 
    Eigen::Isometry3d& boardINhand,
    std::vector<std::vector<Eigen::Isometry3d>>& bINcsvector_inter,
    std::vector<std::vector<Eigen::Isometry3d>>& bINcsvector,
    const std::vector<std::vector<std::vector<Eigen::Isometry3d>>>& callINcall_PnP,
    bool adj_mat[5][5][134],
    OptimizationParams params
) {
    SpatialCalibration calib;
    return calib.calibrate(cameras_matrix, 
                           pattern_3d, 
                           world2hands, 
                           pattern_2ds,
                           camerasINworld_inter,
                           camerasINworld,
                           boardINhand_inter,
                           boardINhand,
                           bINcsvector_inter,
                           bINcsvector, 
                           callINcall_PnP,
                           adj_mat, params);
}

}
