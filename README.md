==CROSS-VALIDATION==


Cross-Validation adalah cara mengukur kemampuan generalisasi model.  
Tujuan dari Cross-Validation ini untuk memastikan bahwa model tidak overfitting hanya pada training data tetapi juga dapat membuat prediksi akurat pada data baru yang tidak terlihat.  
Konsep umum Cross-Validation:  
>membagi data menjadi beberapa subset --> melatih model pada beberapa subset --> mengevaluasi pada subset yang tersisa.



Metode Cross-Validation yang digunakan: K-Fold Cross-Validation  
Konsep K-Fold Cross-Validation:
>-menentukan jumlah fold (k) untuk membagi seluruh dataset menjadi k bagian dengan ukuran yang sama.  
>-melakukan data testing dan data training sebanyak k kali.  
>-menghitung nilai rata-rata MSE dari metrik evaluasi.  


Pemilihan model yang paling stabil dapat dilihat dari rata-rata MSE dan Standard Deviasi MSE yang paling rendah.
>-MSE rendah --> kesalahan prediksi rendah.  
>-Std MSE rendah --> model stabil dan konsisten, tidak overfitting.
