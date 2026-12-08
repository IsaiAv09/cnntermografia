clc; clear; close all;

ruta = uigetdir(pwd, 'Selecciona la carpeta con archivos TXT');
archivos = dir(fullfile(ruta, '*.txt'));

numArchivos = min(29, length(archivos));

figure('Name','Termogramas en orden','NumberTitle','off');

filas = 1;
columnas = 4;

for i = 1:numArchivos
    subplot(filas, columnas, i)
    
    archivo = fullfile(ruta, archivos(i).name);
    temp = load(archivo);
    
    imagesc(temp)
    axis image off
    colormap('parula')
    
    title(archivos(i).name, 'Interpreter','none','FontSize',6)
end

sgtitle('Termogramas en orden (alfabético)')