clear all
close all
clc
instrreset
 
%addpath('utils')

global gv

dev = I_supportSW_openSup('/dev/ttyACM0');
aurora = init_aurora('/dev/ttyUSB0');

gv.dev = dev;
gv.aurora = aurora;

if(~matlab.engine.isEngineShared)
    matlab.engine.shareEngine
end


