function A = readTemperatureTxt(fileName)

A = readmatrix(fileName);

if isempty(A) || all(all(isnan(A)))
    error('No se pudo leer correctamente el archivo: %s', fileName);
end

% Eliminar filas/columnas completamente vacias
A = A(:, any(~isnan(A),1));
A = A(any(~isnan(A),2), :);

% Rellenar NaN si existen
if any(isnan(A(:)))
    nanMask = isnan(A);
    A(nanMask) = mean(A(~nanMask), 'all');
end

end