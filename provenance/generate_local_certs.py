#!/usr/bin/env python3

from cryptography import x509
from cryptography.x509.oid import NameOID, ExtensionOID
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import serialization
from datetime import datetime, timedelta
import os

def generate_certificates():
    """Generate a complete certificate chain for local C2PA testing"""
    
    # Create certs directory
    os.makedirs('certs', exist_ok=True)
    
    print("Generating Root CA...")
    # Generate Root CA private key
    root_key = ec.generate_private_key(ec.SECP256R1())
    
    # Create Root CA certificate
    root_subject = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
        x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, "California"),
        x509.NameAttribute(NameOID.LOCALITY_NAME, "San Francisco"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Test C2PA Root CA"),
        x509.NameAttribute(NameOID.COMMON_NAME, "Test C2PA Root CA"),
    ])
    
    root_cert = (
        x509.CertificateBuilder()
        .subject_name(root_subject)
        .issuer_name(root_subject)
        .public_key(root_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.utcnow())
        .not_valid_after(datetime.utcnow() + timedelta(days=3650))
        .add_extension(
            x509.BasicConstraints(ca=True, path_length=1),
            critical=True,
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_cert_sign=True,
                crl_sign=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(root_key.public_key()),
            critical=False,
        )
        .sign(root_key, hashes.SHA256())
    )
    
    print("Generating signing certificate...")
    # Generate signing certificate private key
    signing_key = ec.generate_private_key(ec.SECP256R1())
    
    # Create signing certificate
    signing_subject = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "IN"),
        x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, "Haryana"),
        x509.NameAttribute(NameOID.LOCALITY_NAME, "Gurgaon"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Aaizel Tech"),
        x509.NameAttribute(NameOID.COMMON_NAME, "AI Forensix"),
    ])
    
    signing_cert = (
        x509.CertificateBuilder()
        .subject_name(signing_subject)
        .issuer_name(root_subject)
        .public_key(signing_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.utcnow())
        .not_valid_after(datetime.utcnow() + timedelta(days=365))
        .add_extension(
            x509.BasicConstraints(ca=False, path_length=None),
            critical=True,
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([
                x509.ExtendedKeyUsageOID.EMAIL_PROTECTION,
            ]),
            critical=False,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(signing_key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(root_key.public_key()),
            critical=False,
        )
        .sign(root_key, hashes.SHA256())
    )
    
    # Save Root CA certificate
    with open('certs/rootCA.pem', 'wb') as f:
        f.write(root_cert.public_bytes(serialization.Encoding.PEM))
    print("✓ Saved Root CA certificate to certs/rootCA.pem")
    
    # Save Root CA private key (for reference only, not used in signing)
    with open('certs/rootCA.key', 'wb') as f:
        f.write(root_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption()
        ))
    print("✓ Saved Root CA private key to certs/rootCA.key")
    
    # Save signing certificate
    with open('certs/signing.pem', 'wb') as f:
        f.write(signing_cert.public_bytes(serialization.Encoding.PEM))
    print("✓ Saved signing certificate to certs/signing.pem")
    
    # Save signing private key in PKCS8 format (required by c2pa)
    with open('certs/private_key.pem', 'wb') as f:
        f.write(signing_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption()
        ))
    print("✓ Saved signing private key to certs/private_key.pem")
    
    # Create certificate chain (signing cert + root CA)
    with open('certs/cert.pem', 'wb') as f:
        f.write(signing_cert.public_bytes(serialization.Encoding.PEM))
        f.write(root_cert.public_bytes(serialization.Encoding.PEM))
    print("✓ Saved certificate chain to certs/cert.pem")
    
    print("\n✅ Certificate generation complete!")
    print("\nGenerated files:")
    print("  - certs/cert.pem (certificate chain for signing)")
    print("  - certs/private_key.pem (private key for signing)")
    print("  - certs/rootCA.pem (root CA certificate)")
    print("  - certs/signing.pem (signing certificate only)")
    
    print("\n⚙️  Update your .env file:")
    print("  CERT_PATH=./certs/cert.pem")
    print("  PRIVATE_KEY_PATH=./certs/private_key.pem")

if __name__ == "__main__":
    generate_certificates()