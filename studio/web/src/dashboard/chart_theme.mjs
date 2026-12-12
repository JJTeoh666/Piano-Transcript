const palette = ['#116c94','#a84720','#367d45','#8c4caf','#bb3a65','#267b78','#80571f','#4b5fc0','#8b695f','#34825c','#a83b37','#725397','#07576c','#735c1a','#bb4b8c','#235e87'];
const versions = ['12.2','12.3','12.4','12.5','12.6','12.7','12.9','13','13.1','13.2','13.3','13.4','13.5','13.6','12.8','13.7'];
export function modelColor(version) {
  const known = versions.indexOf(version);
  if (known >= 0) return palette[known];
  let hash = 0;
  for (const character of String(version)) hash = (hash * 31 + character.charCodeAt(0)) | 0;
  return palette[Math.abs(hash) % palette.length];
}
