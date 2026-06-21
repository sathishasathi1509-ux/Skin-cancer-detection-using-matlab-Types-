%% Skin Cancer Detection System with GUI
% This script launches a GUI for browsing, preprocessing,
% segmentation, and multi-class detection using a trained CNN.
% It automatically matches the CNN input size.

function typesofcancer
    clc; clear; close all;
    %% ---------------- Step 1: Load or Train CNN ----------------
    datasetPath = 'SkinCancerDataset'; % <-- change to your dataset path
    if ~isfile('trainedCNN.mat')
        disp('>> Training CNN... This may take some time.');
        % Load dataset
        imds = imageDatastore(datasetPath, ...
            'IncludeSubfolders', true, ...
            'LabelSource', 'foldernames');
        % Split dataset
        [imdsTrain, imdsVal] = splitEachLabel(imds, 0.8, 'randomized');
        % Use pretrained ResNet-18 (or change to custom CNN)
        net = resnet18;  % If using custom CNN, define layers here instead
        lgraph = layerGraph(net);
        numClasses = numel(categories(imdsTrain.Labels));
        % Replace final layers
        newFc = fullyConnectedLayer(numClasses,'Name','fc_new');
        newCls = classificationLayer('Name','cls_new');
        lgraph = replaceLayer(lgraph,'fc1000',newFc);
        lgraph = replaceLayer(lgraph,'ClassificationLayer_predictions',newCls);
        % Train options
        options = trainingOptions('sgdm',...
            'MaxEpochs',10,...
            'ValidationData',imdsVal,...
            'MiniBatchSize',32,...
            'InitialLearnRate',1e-4,...
            'Plots','training-progress');
        % Train network
        trainedNet = trainNetwork(imdsTrain,lgraph,options);
        % Save model
        save trainedCNN.mat trainedNet
        disp('>> Training complete. Model saved as trainedCNN.mat');
    end
    %% ---------------- Step 2: Launch GUI ----------------
    f = figure('Name','Skin Cancer Detection using CNN',...
               'NumberTitle','off','Position',[200 100 850 600],...
               'MenuBar','none','Resize','off','Color',[0.95 0.95 0.95]);
    % Axes for Images
    ax1 = axes('Parent',f,'Units','pixels','Position',[50 220 300 300]);
    title(ax1,'Input Image');
    ax2 = axes('Parent',f,'Units','pixels','Position',[450 220 300 300]);
    title(ax2,'Processed/Segmented Image');
    % Store handles
    handles.img = [];
    guidata(f,handles);
    % Buttons
    uicontrol('Parent',f,'Style','pushbutton','String','Browse Image',...
              'Position',[50 120 150 40],'FontSize',10,'Callback',@browseImage);
    uicontrol('Parent',f,'Style','pushbutton','String','Preprocess',...
              'Position',[250 120 150 40],'FontSize',10,'Callback',@preprocessImage);
    uicontrol('Parent',f,'Style','pushbutton','String','Segment',...
              'Position',[450 120 150 40],'FontSize',10,'Callback',@segmentImage);
    uicontrol('Parent',f,'Style','pushbutton','String','Detect Cancer',...
              'Position',[650 120 120 40],'FontSize',10,'Callback',@detectCancer);
    uicontrol('Parent',f,'Style','pushbutton','String','Reset',...
              'Position',[350 50 120 40],'FontSize',10,'Callback',@resetSystem);
    %% ---------------- Callback Functions ----------------
    function browseImage(~,~)
        [file,path] = uigetfile({'*.jpg;*.png;*.bmp'},'Select a Dermoscopic Image');
        if isequal(file,0), return; end
        img = imread(fullfile(path,file));
        handles = guidata(f);
        handles.img = img;
        guidata(f,handles);
        axes(ax1); imshow(img); title('Input Image');
        cla(ax2);
    end
    function preprocessImage(~,~)
        handles = guidata(f);
        if isempty(handles.img)
            msgbox('Please upload an image first!','Error','error'); return;
        end
        gray = rgb2gray(handles.img);
        enhanced = imadjust(gray);
        filtered = medfilt2(enhanced,[3 3]);
        handles.procImg = filtered;
        guidata(f,handles);
        axes(ax2); imshow(filtered); title('Preprocessed Image');
    end
    function segmentImage(~,~)
        handles = guidata(f);
        if ~isfield(handles,'procImg')
            msgbox('Preprocess image first!','Error','error'); return;
        end
        level = graythresh(handles.procImg);
        BW = imbinarize(handles.procImg,level);
        BW = bwareafilt(BW,1);
        handles.segImg = BW;
        guidata(f,handles);
        axes(ax2); imshow(BW); title('Segmented Image');
    end
    function detectCancer(~,~)
    handles = guidata(f);
    if isempty(handles.img)
        msgbox('Please upload an image first!','Error','error'); return;
    end
    try
        load trainedCNN.mat trainedNet;
    catch
        msgbox('trainedCNN.mat not found!','Error','error'); return;
    end
    % Resize to CNN input size
    inputSize = trainedNet.Layers(1).InputSize;
    imgResized = imresize(handles.img, inputSize(1:2));
    % Classify
    [label,~] = classify(trainedNet,imgResized);
    % Display only the predicted class
    resultMsg = sprintf('Result: %s', string(label));
    msgbox(resultMsg,'Detection Result');
end
    function resetSystem(~,~)
        cla(ax1); cla(ax2);
        handles.img = [];
        if isfield(handles,'procImg'), handles = rmfield(handles,'procImg'); end
        if isfield(handles,'segImg'), handles = rmfield(handles,'segImg'); end
        guidata(f,handles);
    end
end