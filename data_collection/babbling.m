%%
clear all
close all
clc
instrreset

%% LOAD DATA

load input_data_zeros.mat;
%inp = input;

%% Initialize Aurora
aurora = serial('/dev/ttyUSB0', 'BaudRate', 9600, 'terminator', 'CR', 'BytesAvailableFcnMode', 'terminator');
fopen(aurora);
pause(1);


% send a serial break to ensure default set-up.
serialbreak(aurora)
[reply, count, msg] = fscanf(aurora);
if( count <= 0 )
    error('%s', msg)
elseif( ~strcmpi( reply(1:5), 'RESET') )
    fclose(aurora);
    error('Error: System did not receive the initial RESET');
end

% init the system.
fprintf(aurora, 'INIT '); % note that the extra space is important here.
reply = fscanf(aurora);
%fprintf(['INIT Reply: ', reply])
if( ~strcmpi(reply(1:4), 'OKAY') )
    fclose(aurora);
    error('Error: INIT command failed.');
end

% set up the port handles.
fprintf(aurora, 'PHSR 01');
phsr_reply = fscanf(aurora);
%fprintf(['PHSR 01 Reply: ', phsr_reply]);
loc = 1;
nToFree = hex2dec(phsr_reply(1:2));
loc = loc + 2;
if(nToFree > 0)
    for i = 1:nToFree
        handle = phsr_reply(loc:loc+1);
        fprintf(aurora, 'PHF %s', handle);
        reply = fscanf(aurora);
        if( ~strcmpi(reply(1:4), 'OKAY') )
            fclose(aurora);
            error('Error: PHF command failed.');
        end
        loc = loc + 5;
    end
end

% any port handles need to be initialized?
fprintf(aurora, 'PHSR 02');
phsr_reply = fscanf(aurora);
%fprintf(['PHSR 02 Reply: ', phsr_reply]);
loc = 1;
nToInit = hex2dec(phsr_reply(1:2));
loc = loc + 2;
if(nToInit > 0)
    for i = 1:nToInit
        handle = phsr_reply(loc:loc+1);
        send = sprintf('PINIT %s', handle);
        %fprintf(['Sending... ', send, '\n']);
        fprintf(aurora, send);
        reply = fscanf(aurora);
        if( ~strcmpi(reply(1:4), 'OKAY') )
            fclose(aurora);
            error('Error: PINIT command failed.');
        end
        loc = loc + 5;
    end
end

% any port handle need to be enabled?
fprintf(aurora, 'PHSR 03');
phsr_reply = fscanf(aurora);
%fprintf(['PHSR 03 Reply: ', phsr_reply]);
loc = 1;
nToEnable = hex2dec(phsr_reply(1:2));
loc = loc + 2;
if(nToEnable > 0)
    for i = 1:nToEnable
        handle = phsr_reply(loc:loc+1);
        send = sprintf('PENA %sD', handle);
        %fprintf(['Sending... ', send, '\n']);
        fprintf(aurora, send);
        reply = fscanf(aurora);
        if( ~strcmpi(reply(1:4), 'OKAY') )
            fclose(aurora);
            error('Error: PENA command failed.');
        end
        loc = loc + 5;
    end
end

%% Initialise ISupport

dev = I_supportSW_openSup('/dev/ttyACM0');


%% start tracking.

fprintf(aurora, 'TSTART ');
reply = fscanf(aurora);
%fprintf(['TSTART Reply: ', reply]);
if( ~strcmpi(reply(1:4), 'OKAY') )
    fclose(aurora);
    error('Error: TSTART command failed.');
end

%% change baud rate

fprintf(aurora, 'COMM A0001');
aurora.Baudrate = 230400;
reply = fscanf(aurora)

%% get some data using TX..

pause(0.5);
% 
 rate = 10;% [Hz]
 r = robotics.Rate(rate);
replies = {};
sample = 1;


 for i = 1:length(inp)
     tic
        % set inputs:
        I_supportSW_setSup(0,0,0,inp(i,1),inp(i,2),inp(i,3),0,0,450,450,450,450,450,450,dev); 
        
        % get outputs:
        fprintf(aurora, 'TX 0001'); % 
        replies{sample} = fscanf(aurora);
        
        sample = sample+1;
       waitfor(r);
       disp(i)
 end
 

I_supportSW_setSup(0,0,0,0,0,0,0,0,450,450,450,450,450,450,dev);

 
%% stop tracking.
fprintf(aurora, 'TSTOP ');
reply = fscanf(aurora);
%fprintf(['TSTOP Reply: ', reply]);
if( ~strcmpi(reply(1:4), 'OKAY') )
    fclose(aurora);
    error('Error: TSTOP command failed.');
end


%% Close Aurora and I-Support
fclose(aurora);
delete(aurora);
clear aurora;

fclose(dev);
delete(dev);
clear dev;

%% Save

data = string(datetime(now,'ConvertFrom','datenum'));
save('raw_data' + data + '.mat','replies');
