#!/usr/bin/python3
# hand-eye calibration simulation under visual and hand pose noises
import random
import numpy
import subprocess
import multiprocessing
from matplotlib import pyplot


def simulate(params):
	sim_exe = '../build/multiview_optimized'
	args = ['--seed', str(random.randint(0, 2**30))]
	for arg in params:
		args.append('--' + arg)
		args.append(str(params[arg]))
	
	print("Args : " + str(args))
	p = subprocess.Popen([sim_exe] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
	lines = []
	print("Process Starting")
	while p.poll() is None :
		line = p.stdout.readline()
		if line :
			#print(line)
			lines.append(line)
	print("Subprocess Ending")

	print(lines[-1])
	result = str(lines[-1]).split(' ')
	#print(result)
	print("Printing resuts :")
	print(result[1::2])

	# terror_graph, rerror_graph, terror_visp, rerror_visp, terror_dq, rerror_dq, terror_nonlinear, rerror_nonlinear
	return result[1::2]

def simulate_ntimes(params, n):
  pool = multiprocessing.Pool(None)

  params_vec = [params for x in range(n)]
  results = pool.map(simulate, params_vec)
  mean_std = []
  valid = True

  clean_results = []
  for row in results :
	  print("Len di row = " + str(len(row)))
	  if '-1' in row or len(row) != 14:
		  print("Non valid row")
	  else :
		  clean_results.append(row)

  print("Lunghezza di res = " + str(len(clean_results)))
  if ( len(clean_results) == 0 ) :
	  results = []
	  valid = False
	  print("Not valid or Empty")
  else :
	  results = numpy.float32(clean_results)
	  mean_std = numpy.mean(results, axis=0), numpy.std(results, axis=0)

  print ("######################################")
  print("results: {}".format(results))
  print("######################################\n")
  return valid, mean_std, results


def plot(noises, results, xlabel, filename):
	pyplot.clf()
	pyplot.subplot(2, 1, 1)
	pyplot.errorbar(noises, results[:, 0], yerr=results[:, 14], label='GRAPH_MULTI')
	pyplot.errorbar(noises, results[:, 2], yerr=results[:, 16], label='GRAPH_SINGLE')
	pyplot.errorbar(noises, results[:, 4], yerr=results[:, 18], label='TSAI')
	pyplot.errorbar(noises, results[:, 6], yerr=results[:, 20], label='PARK')
	pyplot.errorbar(noises, results[:, 8], yerr=results[:, 22], label='HORAUD')
	pyplot.errorbar(noises, results[:, 10], yerr=results[:, 24], label='ANDREFF')
	pyplot.errorbar(noises, results[:, 12], yerr=results[:, 26], label='DANIILIDIS')
	pyplot.xlabel(xlabel)
	pyplot.ylabel('trans_error [m]')
	pyplot.legend(loc='upper left')
	pyplot.subplot(2, 1, 2)
	pyplot.errorbar(noises, results[:, 1], yerr=results[:, 15], label='GRAPH_MULTI')
	pyplot.errorbar(noises, results[:, 3], yerr=results[:, 17], label='GRAPH_SINGLE')
	pyplot.errorbar(noises, results[:, 5], yerr=results[:, 19], label='TSAI')
	pyplot.errorbar(noises, results[:, 7], yerr=results[:, 21], label='PARK')
	pyplot.errorbar(noises, results[:, 9], yerr=results[:, 23], label='HORAUD')
	pyplot.errorbar(noises, results[:, 11], yerr=results[:, 25], label='ANDREFF')
	pyplot.errorbar(noises, results[:, 13], yerr=results[:, 27], label='DANIILIDIS')
	pyplot.xlabel(xlabel)
	pyplot.ylabel('rot_error [deg]')
	pyplot.legend(loc='upper left')
	pyplot.savefig(filename)
	pyplot.pause(1.0)


def main():
	random.seed(10)
	
	num_simulations = 20

	default_params = {
		'config': '../Data/SYNTH2707/SYNTH2707_cfg_file.yml',
		'noise': 'true',
		'verbose': 'true',
	}
	
	vnoises = []
	vnoise_results = []
	vnoise_all_results = []
	for vnoise in numpy.arange(0.0, 5.1, 1.0):
		print('vnoise : ' +  str(vnoise))
		params = default_params.copy()
		params['vnoise'] = vnoise

		valid, result, all_results = simulate_ntimes(params, num_simulations)
		
		if valid :
			vnoises.append(vnoise)
			vnoise_all_results.append(all_results)
			vnoise_results.append(numpy.array(result).flatten())

	numpy.save('data/vnoise_axis.npy', numpy.array(vnoises))
	numpy.save('data/vnoise_results.npy', numpy.array(vnoise_all_results))
	vnoise_results = numpy.array(vnoise_results)
	print(vnoise_results)
	plot(vnoises, vnoise_results, 'visual noise [pix]', 'data/vnoise.svg')

	hand2eye_transes = []
	hand2eye_trans_results = []
	hand2eye_trans_all_results = []
	for hand2eye_trans in numpy.arange(0.0, 0.051, 0.01):
		print('tnoise', hand2eye_trans)
		params = default_params.copy()
		params['tnoise'] = hand2eye_trans

		valid, result, all_results = simulate_ntimes(params, num_simulations)
		if ( valid ) :
			hand2eye_transes.append(hand2eye_trans)
			hand2eye_trans_all_results.append(all_results)
			hand2eye_trans_results.append(numpy.array(result).flatten())

	numpy.save('data/tnoise_axis.npy', numpy.array(hand2eye_transes))
	numpy.save('data/tnoise_results.npy', numpy.array(hand2eye_trans_all_results))
	hand2eye_trans_results = numpy.array(hand2eye_trans_results)
	plot(hand2eye_transes, hand2eye_trans_results, 'trans noise [m]', 'data/tnoise.svg')

	hand2eye_rots = []
	hand2eye_rot_results = []
	hand2eye_rot_all_results = []
	for hand2eye_rot in numpy.arange(0.0, 10.1, 1.0):
		print('rnoise', hand2eye_rot)
		params = default_params.copy()
		params['rnoise'] = hand2eye_rot

		valid, result, all_results = simulate_ntimes(params, num_simulations)
		if valid :
			hand2eye_rots.append(hand2eye_rot)
			hand2eye_rot_all_results.append(all_results)
			hand2eye_rot_results.append(numpy.array(result).flatten())

	numpy.save('data/rnoise_axis.npy', numpy.array(hand2eye_rots))
	numpy.save('data/rnoise_results.npy', numpy.array(hand2eye_rot_all_results))
	hand2eye_rot_results = numpy.array(hand2eye_rot_results)
	plot(hand2eye_rots, hand2eye_rot_results, 'rotation noise [deg]', 'data/rnoise.svg')

if __name__ == '__main__':
	main()
