plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "app.planer"
    compileSdk = 35
    defaultConfig {
        applicationId = "app.planer"
        minSdk = 29 // MediaStore.Downloads
        targetSdk = 35
        versionCode = 5
        versionName = "1.4"
        ndk { abiFilters += listOf("arm64-v8a", "x86_64") } // Handys + Emulator
        externalNativeBuild {
            // Sprach-Engine immer optimiert bauen, im Debug-Build wäre sie um ein Vielfaches langsamer
            // c++_shared: die Engine besteht auf arm64 aus mehreren Bibliotheken, die sich eine C++-Laufzeit teilen müssen
            cmake { arguments += listOf("-DCMAKE_BUILD_TYPE=Release", "-DANDROID_STL=c++_shared") }
        }
    }
    ndkVersion = "30.0.16248370"
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
            // ggml object paths are deep; inside a long project path ninja hits Windows MAX_PATH (260)
            buildStagingDirectory = file("${System.getProperty("user.home")}/.planer-cxx")
        }
    }
    // Derselbe Schlüssel wie der Debug-Build: Updates lassen sich über die vorhandene App installieren
    buildTypes {
        release {
            signingConfig = signingConfigs.getByName("debug")
            // Ungenutzten Bibliothekscode weglassen: macht zwei Drittel der APK aus
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"))
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { compose = true }
    testOptions.unitTests {
        isIncludeAndroidResources = true // Oberfläche und Widget im Test
        all {
            it.systemProperty("java.io.tmpdir", it.temporaryDir.path) // Testdateien nach build/ statt in den Temp-Ordner des PCs
            it.setForkEvery(1) // Compose behält Zustand je JVM: Jede Testklasse mit Oberfläche braucht ihre eigene
        }
    }
    packaging { jniLibs.useLegacyPackaging = true } // Bibliotheken entpacken: ggml sucht seine CPU-Varianten in einem Ordner
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.12.01"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-core")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("com.journeyapps:zxing-android-embedded:4.3.0") // Strichcodes lesen, auf dem Handy und ohne Google-Dienste
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.14.1") // echtes SQLite und org.json im JVM-Test
}
