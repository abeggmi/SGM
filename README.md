# SGM_OPENCL
SGM implementation on OpenCL using Python API (Pyopencl)

Implementation of SGM stereo matching algorithm using SAD cost function on Color ID of the images. The Images are matched using a colored structured light pattern which is projected on both images. 

## Prepare Environment

The Python Script should be run in a virtual environment. 

* Create virtual environment in side folder: `python -m venv c:\path\to\venv`
* Activate virtual environment: `C:\> <venv>\Scripts\activate.bat`
* Install requirements: `pip install -r requirements.txt`

## Run Code From Python

The SGM class is available in the `sgm_opencl.py` file. To instantiate this class you need the `config.toml` file. Here you can choose all settings concerning the stereo vision pipeline.

Instantiate Class

`config = toml.load("config.toml")`

`sgm = SGM(config, width, height)`

Execute Stereo Matching for two images

`left_disp, right_disp = sgm.match(left, right)`

Where `left` and `right`are two RGB images of type float32. 

### Remark

If you run the code on BREL stereo vision data which consit of 3 input images you have to hand over the type of matching Center Left "CL" or Center Right "CR". This makes sure, that the correct focal length and baseline are selected. (Only important if you are in depth consistency check mode). 

`left_disp, right_disp = sgm.match(left, right, "CL")`
`left_disp, right_disp = sgm.match(left, right, "CR")`

## Example Script

In the `main.py` file you find an example how to match a folder of stereo matching image pairs. Simply adjust the `config.toml` file to your needs and add the folder path in the `config.toml`file as well (`folder_path`variable)
