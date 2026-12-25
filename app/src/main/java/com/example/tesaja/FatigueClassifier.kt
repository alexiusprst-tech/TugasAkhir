package com.example.tesaja

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.util.concurrent.atomic.AtomicBoolean

class FatigueClassifier(
    context: Context,
    modelAssetName: String,
    numThreads: Int = 4,
    useXnnpack: Boolean = true
) {

    private val interpreter: Interpreter
    val inputSize: Int
    private val closed = AtomicBoolean(false)

    // Buffer dialokasikan sekali saja agar tidak memicu GC tiap frame
    private val pixelBuffer: IntArray
    private val inputBuffer: ByteBuffer
    private val outputArray = Array(1) { FloatArray(1) }

    init {
        val options = Interpreter.Options().apply {
            setNumThreads(numThreads)
            setUseXNNPACK(useXnnpack)
        }
        interpreter = Interpreter(loadModelFile(context, modelAssetName), options)

        // Baca dimensi input langsung dari tensor model (mendukung 224x224 maupun 160x160)
        val inputShape = interpreter.getInputTensor(0).shape() // [1, H, W, 3]
        inputSize = if (inputShape.size >= 3 && inputShape[1] > 0) inputShape[1] else 224

        pixelBuffer = IntArray(inputSize * inputSize)
        inputBuffer = ByteBuffer.allocateDirect(1 * inputSize * inputSize * 3 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    }

    private fun loadModelFile(context: Context, assetName: String): MappedByteBuffer {
        context.assets.openFd(assetName).use { afd ->
            FileInputStream(afd.fileDescriptor).use { fis ->
                val channel = fis.channel
                return channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
            }
        }
    }

    /**
     * Mengembalikan probabilitas sigmoid (0f..1f).
     * Lapisan normalisasi Rescaling(-1..1) tertanam di dalam graf model .tflite,
     * sehingga nilai masukan piksel tetap pada rentang 0..255f.
     */
    fun predict(bitmap: Bitmap): Float {
        if (closed.get()) return 0f

        val resized = if (bitmap.width == inputSize && bitmap.height == inputSize) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true)
        }

        resized.getPixels(pixelBuffer, 0, inputSize, 0, 0, inputSize, inputSize)
        if (resized !== bitmap) resized.recycle()

        inputBuffer.rewind()
        for (pixel in pixelBuffer) {
            inputBuffer.putFloat(((pixel shr 16) and 0xFF).toFloat()) // R
            inputBuffer.putFloat(((pixel shr 8) and 0xFF).toFloat())  // G
            inputBuffer.putFloat((pixel and 0xFF).toFloat())          // B
        }

        outputArray[0][0] = 0f
        interpreter.run(inputBuffer, outputArray)
        return outputArray[0][0]
    }

    fun close() {
        if (closed.compareAndSet(false, true)) {
            interpreter.close()
        }
    }

    companion object {
        /**
         * Memuat model TFLite secara aman jika berkas aset sudah tersedia di folder assets/.
         * Mengembalikan null jika model belum ditambahkan (mis. head/posture sebelum pelatihan selesai).
         */
        fun createIfAssetExists(
            context: Context,
            modelAssetName: String,
            numThreads: Int = 4,
            useXnnpack: Boolean = true
        ): FatigueClassifier? {
            return runCatching {
                context.assets.openFd(modelAssetName).close()
                FatigueClassifier(context, modelAssetName, numThreads, useXnnpack)
            }.getOrNull()
        }
    }
}
