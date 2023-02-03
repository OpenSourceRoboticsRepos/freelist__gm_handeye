#!/usr/bin/python3
import numpy
from matplotlib import pyplot

all_plots = True
data_folder = 'last_data'

def plot(ticks, results, xlabel, col, filename, terror_min = -0.05,	terror_max = 2.5,	rerror_min = -0.5,	rerror_max = 2.5):

	means = []
	stds = []
	for result in results:
		mean = numpy.mean(result, axis=0)
		std = numpy.std(result, axis=0)

		means.append(mean)
		stds.append(std)

	means = numpy.array(means)
	stds = numpy.array(stds)

	pyplot.subplot(2, 3, col)
	pyplot.plot(ticks, means[:, 0], label='GRAPH_MULTI', marker="*", markersize=8, zorder=9)
	pyplot.plot(ticks, means[:, 2], label='GRAPH_SINGLE', marker="o", markersize=8, zorder=8)
	if all_plots:
	  pyplot.plot(ticks, means[:, 4], label='TSAI [20]', marker="v", markersize=8, zorder=7)
	  pyplot.plot(ticks, means[:, 6], label='PARK [12]', marker="^", markersize=8, zorder=6)
	  pyplot.plot(ticks, means[:, 8], label='HORAUD [14]', marker="s", markersize=8, zorder=5)
	  pyplot.plot(ticks, means[:, 10], label='ANDREFF [15]', marker="p", markersize=8, zorder=4)
	  pyplot.plot(ticks, means[:, 12], label='DANIILIDIS [10]', marker="x", markersize=8, zorder=3)
	  pyplot.plot(ticks, means[:, 14], label='SHAH [-]', marker="D", markersize=8, zorder=2)
	  pyplot.plot(ticks, means[:, 16], label='LI [-]', marker="1", markersize=8, zorder=1)
	pyplot.ylim(ymin=terror_min, ymax=terror_max)
	pyplot.grid()
	
	pyplot.subplot(2, 3, col+3)
	pyplot.plot(ticks, means[:, 1], label='GRAPH_MULTI', marker="*", markersize=8, zorder=9)
	pyplot.plot(ticks, means[:, 3], label='GRAPH_SINGLE', marker="o", markersize=8, zorder=8)
	if all_plots:
	  pyplot.plot(ticks, means[:, 5], label='TSAI [20]', marker="v", markersize=8, zorder=7)
	  pyplot.plot(ticks, means[:, 7], label='PARK [12]', marker="^", markersize=8, zorder=6)
	  pyplot.plot(ticks, means[:, 9], label='HORAUD [14]', marker="s", markersize=8, zorder=5)
	  pyplot.plot(ticks, means[:, 11], label='ANDREFF [15]', marker="p", markersize=8, zorder=4)
	  pyplot.plot(ticks, means[:, 13], label='DANIILIDIS [10]', marker="x", markersize=8, zorder=3)
	  pyplot.plot(ticks, means[:, 15], label='SHAH [-]', marker="D", markersize=8, zorder=2)
	  pyplot.plot(ticks, means[:, 17], label='LI [-]', marker="1", markersize=8, zorder=1)
	pyplot.xlabel(xlabel)
	pyplot.ylim(ymin=rerror_min, ymax=rerror_max)	
	pyplot.grid()


def plot_pinhole():
	do_vnoise = True
	do_tnoise = True
	do_rnoise = True

	fig = pyplot.figure(figsize=(12, 4))
	pyplot.subplot(2, 3, 1)
	pyplot.ylabel('Translation\nerror [m]')
	pyplot.subplot(2, 3, 4)
	pyplot.ylabel('Rotation\nerror [deg]')

	if do_vnoise:
		vnoises = numpy.load(data_folder + '/vnoise_axis.npy')
		vnoise_results = numpy.load(data_folder + '/vnoise_results.npy', allow_pickle=True)
		if all_plots:
		  plot(vnoises, vnoise_results, 'Visual noise [pix]', 1, 'vnoise.svg')
		else:
		  plot(vnoises, vnoise_results, 'Visual noise [pix]', 1, 'vnoise.svg', terror_min=-0.05, terror_max=0.2, rerror_min=-0.05, rerror_max=0.2)

	if do_tnoise:
		tnoises = numpy.load(data_folder + '/tnoise_axis.npy')
		tnoise_results = numpy.load(data_folder + '/tnoise_results.npy', allow_pickle=True)
		if all_plots:
		  plot(tnoises, tnoise_results, 'Translation noise [m]', 2, 'tnoise.svg', terror_max=1.0, rerror_min=-0.1, rerror_max=0.5)
		else:
		  plot(tnoises, tnoise_results, 'Translation noise [m]', 2, 'tnoise.svg', terror_min=-0.1, terror_max=0.4, rerror_min=-0.1, rerror_max=0.3)

	if do_rnoise:
		rnoises = numpy.load(data_folder + '/rnoise_axis.npy')
		rnoise_results = numpy.load(data_folder + '/rnoise_results.npy', allow_pickle=True)
		if all_plots:
		  plot(rnoises, rnoise_results, 'Rotation noise [deg]', 3, 'rnoise.svg', terror_max=2.2, rerror_min=-0.1, rerror_max=1.0)
		else:
		  plot(rnoises, rnoise_results, 'Rotation noise [deg]', 3, 'rnoise.svg', terror_min=-0.1, terror_max=0.5, rerror_min=-0.1, rerror_max=0.4)

	ax = pyplot.subplot(2, 3, 1)
	handles, labels = ax.get_legend_handles_labels()

	pyplot.tight_layout()
	pyplot.subplots_adjust(bottom=0.25)
	fig.legend(handles, labels, loc='lower center', ncol=3)

	pyplot.savefig(data_folder + '/pinhole_result.svg')
	pyplot.show()

if __name__ == '__main__':
	plot_pinhole()
