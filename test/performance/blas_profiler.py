import argparse
import json
import glob
import matplotlib.pyplot as plt
import subprocess
import os

MKL_UNSUPPORTED = (
    "BatchedTridiagonalSolve"
)

CUBLAS_UNSUPPORTED = (

)


def get_args():
    parser = argparse.ArgumentParser(description='Compile, profile and plot BLAS provider routines')
    parser.add_argument("-bd", "--build_dir", type=str, help="Build directory", required=True)
    parser.add_argument("-t", "--task", type=str, help="Decide which task to run", required=True)
    parser.add_argument("-p", "--preset", type=str, help="Preset, defaults to gcc-ofast-lto", default="gcc-ofast-lto")
    parser.add_argument("-b", "--build", action='store_true', help="If true, it builds the code")
    parser.add_argument("-r", "--run", action='store_true', help="If true, it runs the profiler")
    parser.add_argument("-pd", "--plot_dir", type=str, help="Directories where the performance jsons are")
    parser.add_argument("--plot", action='store_true', help="If true, it plots the profiler results")
    parser.add_argument("-s", "--save", action='store_true', help="If true, it saves the plots")
    return parser.parse_args()


def run(command):
    try:
        subprocess.run(command, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    except subprocess.CalledProcessError as err:
        print("err:{} | stdout={} | stderr={}".format(err, err.stdout, err.stderr))
        raise


def build(args):
    if not args.build:
        return

    print("running cmake...")
    run("cmake {} --preset={}".format(args.build_dir, args.preset))

    print("building...")
    run("ninja -C {}/cmake-build-{} MklBlasProfiler CublasProfiler".format(args.build_dir, args.preset))


def profile(args):
    if not args.run:
        return
    if not os.path.isdir(args.plot_dir):
        os.mkdir(args.plot_dir)

    if args.task not in MKL_UNSUPPORTED:
        print("running mkl profiler single precision...")
        run("{}/cmake-build-{}/bin/MklBlasProfiler {}/mklblas {} float".format(args.build_dir, args.preset,
                                                                               args.plot_dir, args.task))

        print("running mkl profiler double precision...")
        run("{}/cmake-build-{}/bin/MklBlasProfiler {}/mklblas {} double".format(args.build_dir, args.preset,
                                                                                args.plot_dir,
                                                                                args.task))

    if args.task not in CUBLAS_UNSUPPORTED:
        print("running cuda profiler single precision...")
        run("{}/cmake-build-{}/bin/CublasProfiler {}/cublas {} float".format(args.build_dir, args.preset, args.plot_dir,
                                                                             args.task))

        print("running cuda profiler double precision...")
        run("{}/cmake-build-{}/bin/CublasProfiler {}/cublas {} double".format(args.build_dir, args.preset,
                                                                              args.plot_dir,
                                                                              args.task))


def plot(args):
    plot_dir = args.plot_dir

    class Perf:
        def __init__(self):
            self.percentiles = []
            self.percentile_values = []
            self.scale = ""
            self.median = None
            self.stdev = None

        def from_json(self, json_file):
            with open(json_file, "r") as f:
                j = json.load(f)
                self.percentiles = sorted([float(x) for x in j["percentiles"].keys()])
                self.percentile_values = sorted([float(x) for x in j["percentiles"].values()])
                self.median = j["median"]
                self.stdev = j["stdev"]
                self.scale = j["scale"]

    def get_n(f):
        return int(f.split(".")[2])

    def get_n_vector(files):
        return list(sorted(set([get_n(x) for x in files])))

    task = args.task
    mkl_files = glob.glob('{}/mklblas*.{}.*json'.format(plot_dir, task))
    cublas_files = glob.glob('{}/cublas*.{}.*json'.format(plot_dir, task))
    if args.task not in MKL_UNSUPPORTED and args.task not in CUBLAS_UNSUPPORTED:
        assert (len(mkl_files) == len(cublas_files))

    if args.task not in MKL_UNSUPPORTED:
        files = mkl_files
    else:
        files = cublas_files
    N = get_n_vector(files)
    if args.task not in MKL_UNSUPPORTED and args.task not in CUBLAS_UNSUPPORTED:
        assert (len(N) == len(get_n_vector(cublas_files)) and all(
            [N[i] == get_n_vector(cublas_files)[i] for i in range(len(N))]))

    def plot_single(mkl, cublas, n):
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111)
        ax.plot(mkl.percentiles, mkl.percentile_values, '-xb', label="{} MKL".format(task))
        ax.plot(cublas.percentiles, cublas.percentile_values, '-xk', label="{} cuBlas".format(task))
        ax.set_xlabel("Percentiles")
        ax.set_ylabel(mkl.scale)
        ax.legend(loc='best')
        if args.save:
            plt.savefig("{}/{}_{}.pdf".format(plot_dir, task, n), format="pdf")

    mkl_perfs_single = {}
    cublas_perfs_single = {}
    mkl_perfs_double = {}
    cublas_perfs_double = {}
    for f in files:
        mkl_file = f.replace("cu", "mkl")
        cublas_file = f.replace("mkl", "cu")

        if args.task not in MKL_UNSUPPORTED:
            mkl_perf = Perf()
            mkl_perf.from_json(mkl_file)
            if "float" in f.lower():
                mkl_perfs_single[get_n(mkl_file)] = mkl_perf
            else:
                mkl_perfs_double[get_n(mkl_file)] = mkl_perf

        if args.task not in CUBLAS_UNSUPPORTED:
            cublas_perf = Perf()
            cublas_perf.from_json(cublas_file)
            if "float" in f.lower():
                cublas_perfs_single[get_n(cublas_file)] = cublas_perf
            else:
                cublas_perfs_double[get_n(cublas_file)] = cublas_perf

        # plot_single(mkl_perf, cublas_perf, get_n(mkl_file))

    def plot_multiple(mkl_s, mkl_d, cublas_s, cublas_d):
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111)

        def plot(x, label, colour):
            ax.plot(N, [x[n].median for n in N], '-x' + colour, label=label)
            ax.fill_between(N, [x[n].median - x[n].stdev for n in N], [x[n].median + x[n].stdev for n in N], alpha=0.5,
                            color=colour)

        if args.task not in MKL_UNSUPPORTED:
            plot(mkl_s, "{} MKL - Single".format(task), 'b')
            plot(mkl_d, "{} MKL - Double".format(task), 'r')
        if args.task not in CUBLAS_UNSUPPORTED:
            plot(cublas_s, "{} cuBlas - Single".format(task), 'g')
            plot(cublas_d, "{} cuBlas - Double".format(task), 'k')
        ax.set_xlabel("Dimension")
        if args.task not in MKL_UNSUPPORTED:
            ax.set_ylabel(mkl_s[N[0]].scale)
        else:
            ax.set_ylabel(cublas_s[N[0]].scale)

        ax.legend(loc='best')
        if args.save:
            plt.savefig("{}/{}_scale.pdf".format(plot_dir, task), format="pdf")

    plot_multiple(mkl_perfs_single, mkl_perfs_double, cublas_perfs_single, cublas_perfs_double)
    if args.plot:
        plt.show()


def main():
    args = get_args()
    build(args)
    profile(args)
    plot(args)


if __name__ == "__main__":
    main()
