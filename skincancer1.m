clc;
clear;

% Step 1: Load Image
[filename, pathname] = uigetfile({'.jpg;.png'}, 'Select a Skin Lesion Image');
if isequal(filename,0)
    disp('No image selected.');
    return;
end
img = imread(fullfile(pathname, filename));
img = imresize(img, [256 256]);

% Step 2: Preprocessing
gray = rgb2gray(img);
enhanced = imadjust(gray);

% Step 3: Segmentation
bw = imbinarize(enhanced);
bw = imfill(bw, 'holes');
bw = bwareaopen(bw, 50);

% Step 4: Feature Extraction
stats = regionprops(bw, 'Area', 'Perimeter', 'Eccentricity', 'Solidity');
if isempty(stats)
    disp('No lesion detected!');
    return;
end
features = [stats.Area, stats.Perimeter, stats.Eccentricity, stats.Solidity];

% Step 5: Dummy Classification (Random for now)
% Replace with real trained model later
if features(1) > 1000  % Simple condition, not accurate
    disp('Result: Possible Malignant (Cancer Detected)');
else
    disp('Result: Likely Benign (No Cancer)');
end

% Step 6: Show Image
imshow(img);
title('Skin Lesion');
